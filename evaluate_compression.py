import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from mobilenetv2 import mobilenetv2
from dataloader import get_cifar10
from compressed_model import compress_model_weights
from compressed_inference import CompressedMobileNetV2
from memory_analysis import analyze_model_memory


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", required=True)

    parser.add_argument(
        "--weight-bits",
        type=int,
        choices=[2, 3, 4, 5, 6, 7, 8, 32],
        default=8
    )

    parser.add_argument(
        "--activation-bits",
        type=int,
        choices=[2, 3, 4, 5, 6, 7, 8, 32],
        default=8
    )

    parser.add_argument("--weight-overrides", default="{}")
    parser.add_argument("--activation-overrides", default="{}")

    parser.add_argument(
        "--activation-mode",
        choices=["tensor", "channel"],
        default="tensor"
    )

    parser.add_argument(
        "--activation-mode-overrides",
        default="{}"
    )

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--width-mult", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=int, default=5000)

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test"
    )

    parser.add_argument("--data-root", default=None)

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    parser.add_argument("--max-batches", type=int, default=None)

    parser.add_argument(
        "--output-dir",
        default="results/compression"
    )

    parser.add_argument(
        "--baseline-accuracy",
        type=float,
        default=None
    )

    parser.add_argument("--run-name", default=None)
    parser.add_argument("--wandb", action="store_true")

    return parser.parse_args()


def load_model(args):

    model = mobilenetv2(
        num_classes=10,
        width_mult=args.width_mult,
        dropout=args.dropout
    )

    # Load the raw state dictionary saved in best.pth.
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint, strict=True)

    return model.eval()


@torch.inference_mode()
def evaluate_compressed(
    model,
    loader,
    device,
    max_batches=None
):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    total = 0
    correct = 0
    running_loss = 0.0

    original_activation_bytes = 0
    stored_activation_bytes = 0
    activation_metadata_bytes = 0

    peak_original_boundary_bytes = 0
    peak_stored_boundary_bytes = 0

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    for batch_idx, (images, labels) in enumerate(loader):

        if (
            max_batches is not None
            and batch_idx >= max_batches
        ):
            break

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()

        total += batch_size

        stats = model.activation_statistics()

        original_activation_bytes += stats[
            "original_activation_bytes"
        ]

        stored_activation_bytes += stats[
            "stored_activation_bytes"
        ]

        activation_metadata_bytes += stats[
            "activation_metadata_bytes"
        ]

        peak_original_boundary_bytes = max(
            peak_original_boundary_bytes,
            stats["peak_original_boundary_bytes"]
        )

        peak_stored_boundary_bytes = max(
            peak_stored_boundary_bytes,
            stats["peak_stored_boundary_bytes"]
        )

        if (batch_idx + 1) % 20 == 0:

            print(
                f"Batch {batch_idx + 1}/{len(loader)} | "
                f"Accuracy: {100.0 * correct / total:.2f}%",
                flush=True
            )

    if total == 0:
        raise RuntimeError("No samples evaluated")

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return {
        "accuracy": 100.0 * correct / total,

        "loss": running_loss / total,

        "samples": total,

        "evaluation_time_seconds": elapsed,

        "samples_per_second": total / elapsed,

        "original_activation_bytes":
            original_activation_bytes,

        "stored_activation_bytes":
            stored_activation_bytes,

        "activation_metadata_bytes":
            activation_metadata_bytes,

        "activation_compression_ratio": (
            original_activation_bytes
            / stored_activation_bytes
        ),

        "peak_original_boundary_bytes":
            peak_original_boundary_bytes,

        "peak_stored_boundary_bytes":
            peak_stored_boundary_bytes,

        "peak_boundary_compression_ratio": (
            peak_original_boundary_bytes
            / peak_stored_boundary_bytes
        )
    }


def main():

    args = parse_args()

    if args.max_batches is not None and args.max_batches <= 0:
        raise ValueError("max-batches must be positive")

    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if args.device == "auto" else torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    weight_overrides = json.loads(args.weight_overrides)

    activation_overrides = json.loads(
        args.activation_overrides
    )

    activation_mode_overrides = json.loads(
        args.activation_mode_overrides
    )

    if not isinstance(activation_mode_overrides, dict):
        raise ValueError(
            "Activation mode overrides must be a JSON object"
        )

    smoke_test = args.max_batches is not None

    run_name = args.run_name or (
        f"W{args.weight_bits}_A{args.activation_bits}"
    )

    if args.run_name is None:

        if args.activation_mode == "channel":
            run_name += "_PC"

        if activation_mode_overrides:
            import hashlib

            mode_hash = hashlib.sha256(
                json.dumps(
                    activation_mode_overrides,
                    sort_keys=True
                ).encode()
            ).hexdigest()[:10]

            run_name += f"_M{mode_hash}"

    if smoke_test:
        run_name = f"smoke_{run_name}"

    output_dir = (
        Path(args.output_dir)
        / args.split
        / run_name
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Device:", device)
    print("Checkpoint:", args.checkpoint)
    print("Weight bits:", args.weight_bits)
    print("Activation bits:", args.activation_bits)
    print("Activation mode:", args.activation_mode)
    print("Activation mode overrides:", activation_mode_overrides)
    print("Evaluation split:", args.split)
    print("Smoke test:", smoke_test)

    if args.split == "val":

        if args.val_size <= 0:
            raise ValueError("Validation size must be positive")

        _, loader, _ = get_cifar10(
            batchsize=args.batch_size,
            data_root=args.data_root,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            val_size=args.val_size,
            seed=args.seed
        )

    else:

        _, loader = get_cifar10(
            batchsize=args.batch_size,
            data_root=args.data_root,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            val_size=0,
            seed=args.seed
        )

    model = load_model(args)

    model = compress_model_weights(
        model,
        weight_bits=args.weight_bits,
        layer_bits=weight_overrides,
        inplace=True
    )

    model_stats = analyze_model_memory(model)

    layer_details = model_stats.pop("layer_details")

    model = CompressedMobileNetV2(
        model,
        activation_bits=args.activation_bits,
        activation_overrides=activation_overrides,
        activation_mode=args.activation_mode,
        activation_mode_overrides=activation_mode_overrides
    ).to(device)

    config = {
        **vars(args),

        "architecture": "MobileNetV2",

        "dataset": "CIFAR10",

        "weight_overrides": weight_overrides,

        "activation_overrides": activation_overrides,
        "activation_mode_overrides": activation_mode_overrides,

        "device_used": str(device),

        "torch_version": str(torch.__version__),

        "smoke_test": smoke_test
    }

    run = None

    if args.wandb:

        import wandb

        group = (
            "smoke-tests"
            if smoke_test
            else (
                "compression-tuning"
                if args.split == "val"
                else "compression"
            )
        )

        run = wandb.init(
            entity="ncs25m521-iitm",
            project="CS6886W-Assignment2",
            name=run_name,
            group=group,
            job_type="compression-evaluation",
            config=config
        )

    try:

        evaluation_stats = evaluate_compressed(
            model,
            loader,
            device,
            args.max_batches
        )

        results = {
            "run_name": run_name,

            "weight_bits": args.weight_bits,

            "activation_bits": args.activation_bits,

            "activation_mode": args.activation_mode,

            "activation_mode_overrides":
                activation_mode_overrides,

            "split": args.split,

            "smoke_test": smoke_test,

            **model_stats,

            **evaluation_stats
        }

        results[f"{args.split}_accuracy"] = results["accuracy"]
        results[f"{args.split}_loss"] = results["loss"]
        results[f"{args.split}_samples"] = results["samples"]

        if args.baseline_accuracy is not None:

            results["baseline_accuracy"] = (
                args.baseline_accuracy
            )

            results["accuracy_drop_pp"] = (
                args.baseline_accuracy
                - results["accuracy"]
            )

        with open(output_dir / "config.json", "w") as f:
            json.dump(config, f, indent=4)

        with open(output_dir / "weight_layers.json", "w") as f:
            json.dump(layer_details, f, indent=4)

        with open(output_dir / "activation_layers.json", "w") as f:

            json.dump(
                model.activation_statistics()[
                    "activation_details"
                ],
                f,
                indent=4
            )

        if run is not None:

            run.log(results)

            run.summary.update(results)

        # Write completion marker after evaluation and logging.
        temporary_file = output_dir / "metrics.tmp"

        with open(temporary_file, "w") as f:
            json.dump(results, f, indent=4)

        temporary_file.replace(output_dir / "metrics.json")

        print("\nEvaluation results")

        print(json.dumps(results, indent=4))

        print("\nResults saved to:", output_dir)

    finally:

        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
