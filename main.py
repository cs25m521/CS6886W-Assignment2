import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import wandb

from mobilenetv2 import mobilenetv2
from dataloader import get_cifar10
from train import train_one_epoch, evaluate
from checkpoint_storage import upload_checkpoint


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--width-mult", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--data-root", type=str, default=None)

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/baseline"
    )

    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument(
        "--artifact-interval",
        type=int,
        default=5
    )

    parser.add_argument(
        "--artifact-name",
        type=str,
        default="mobilenetv2-baseline-checkpoint"
    )

    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None
    )


    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(state, path):
    # Atomic replacement protects the previous checkpoint
    # if saving is interrupted.
    temp_path = path.with_suffix(".tmp")
    torch.save(state, temp_path)
    os.replace(temp_path, path)


def save_history(history, path):
    temp_path = path.with_suffix(".tmp")

    with open(temp_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys())
        )
        writer.writeheader()
        writer.writerows(history)

    os.replace(temp_path, path)


def main():

    args = parse_args()

    if args.epochs < 1:
        raise ValueError("Epochs must be positive")

    if args.max_batches is not None and args.max_batches < 1:
        raise ValueError("max-batches must be positive")

    if args.val_size <= 0:
        raise ValueError("Validation size must be positive")

    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    smoke_test = args.max_batches is not None

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    latest_path = checkpoint_dir / "latest.pth"
    best_path = checkpoint_dir / "best.pth"

    print("Device:", device)
    print("Smoke test:", smoke_test)

    train_loader, val_loader, test_loader = get_cifar10(
        batchsize=args.batch_size,
        data_root=args.data_root,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        val_size=args.val_size,
        seed=args.seed
    )

    model = mobilenetv2(
        num_classes=10,
        width_mult=args.width_mult,
        dropout=args.dropout
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=args.label_smoothing
    )

    eval_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=True
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    buffer_bytes = sum(
        b.numel() * b.element_size()
        for b in model.buffers()
    )

    model_bytes = parameter_bytes + buffer_bytes

    print("Parameters:", parameter_count)
    print("Model bytes:", model_bytes)
    print("Model size (MiB):", model_bytes / 1024**2)

    start_epoch = 0
    best_val_acc = -1.0
    best_model_state = None
    history = []
    run_id = None

    # Resume training from a trusted checkpoint.
    if args.resume:

        checkpoint = torch.load(
            args.resume,
            map_location="cpu",
            weights_only=False
        )

        # Prevent incompatible training configurations.
        resume_keys = [
            "epochs", "batch_size", "lr", "momentum",
            "weight_decay", "label_smoothing",
            "width_mult", "dropout", "val_size",
            "seed", "max_batches"
        ]

        for key in resume_keys:
            if checkpoint["config"][key] != getattr(args, key):
                raise ValueError(
                    f"Resume configuration mismatch: {key}"
                )

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])

        start_epoch = checkpoint["epoch"]
        best_val_acc = checkpoint["best_val_acc"]
        best_model_state = checkpoint["best_model"]
        history = checkpoint["history"]
        run_id = checkpoint.get("wandb_run_id")

        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])

        train_loader.generator.set_state(
            checkpoint["loader_rng"]
        )

        if device.type == "cuda":
            cuda_rng = checkpoint.get("cuda_rng")

            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

        print("Resuming from epoch:", start_epoch)

    run = None

    if args.wandb:

        run = wandb.init(
            entity="ncs25m521-iitm",
            project="CS6886W-Assignment2",
            name=(
                "baseline-smoke-test"
                if smoke_test
                else "mobilenetv2-fp32-baseline"
            ),
            group="smoke-tests" if smoke_test else "baseline",
            job_type="baseline-training",
            id=run_id,
            resume="allow" if run_id else None,
            config={
                **vars(args),
                "architecture": "MobileNetV2",
                "dataset": "CIFAR-10",
                "optimizer": "SGD",
                "scheduler": "CosineAnnealingLR",
                "initial_stride": 1,
                "weight_bits": 32,
                "activation_bits": 32,
                "parameter_count": parameter_count,
                "model_bytes": model_bytes,
                "model_size_mb": model_bytes / 1e6,
                "model_size_mib": model_bytes / 1024**2,
                "torch_version": str(torch.__version__),
                "device_used": str(device),
                "smoke_test": smoke_test
            }
        )

    try:

        for epoch in range(start_epoch, args.epochs):

            current_lr = optimizer.param_groups[0]["lr"]

            train_metrics = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                max_batches=args.max_batches
            )

            val_metrics = evaluate(
                model,
                val_loader,
                eval_criterion,
                device,
                max_batches=args.max_batches
            )

            metrics = {
                "epoch": epoch + 1,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "learning_rate": current_lr,
                "train_time": train_metrics["time"],
                "val_time": val_metrics["time"],
                "train_samples": train_metrics["samples"],
                "val_samples": val_metrics["samples"]
            }

            history.append(metrics)

            print(
                f"Epoch {epoch + 1}/{args.epochs} | "
                f"Train Loss: {metrics['train_loss']:.4f} | "
                f"Train Acc: {metrics['train_accuracy']:.2f}% | "
                f"Val Loss: {metrics['val_loss']:.4f} | "
                f"Val Acc: {metrics['val_accuracy']:.2f}% | "
                f"Time: {metrics['train_time']:.2f}s",
                flush=True
            )

            if val_metrics["accuracy"] > best_val_acc:

                best_val_acc = val_metrics["accuracy"]

                best_model_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

                save_checkpoint(
                    best_model_state,
                    best_path
                )

            scheduler.step()

            state = {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "best_model": best_model_state,
                "history": history,
                "config": vars(args),
                "wandb_run_id": run.id if run else None,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "loader_rng": train_loader.generator.get_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state_all()
                    if device.type == "cuda"
                    else None
                )
            }

            save_checkpoint(state, latest_path)

            save_history(
                history,
                output_dir / "history.csv"
            )

            if run:
                run.log(metrics, step=epoch + 1)

                periodic_upload = (
                    args.artifact_interval > 0
                    and (epoch + 1) % args.artifact_interval == 0
                )

                controlled_pause = (
                    args.stop_after_epoch is not None
                    and epoch + 1 >= args.stop_after_epoch
                    and epoch + 1 < args.epochs
                )

                if periodic_upload or controlled_pause:
                    upload_checkpoint(
                        run,
                        output_dir,
                        epoch + 1,
                        args.artifact_name
                    )

            if (
                args.stop_after_epoch is not None
                and epoch + 1 >= args.stop_after_epoch
                and epoch + 1 < args.epochs
            ):
                print("Training paused. Checkpoint saved.")
                return

        # Evaluate the best validation checkpoint.
        model.load_state_dict(best_model_state)

        test_metrics = evaluate(
            model,
            test_loader,
            eval_criterion,
            device,
            max_batches=args.max_batches
        )

        final_metrics = {
            "best_val_accuracy": best_val_acc,
            "test_accuracy": test_metrics["accuracy"],
            "test_loss": test_metrics["loss"],
            "test_samples": test_metrics["samples"],
            "model_size_mb": model_bytes / 1e6,
            "model_size_mib": model_bytes / 1024**2
        }

        print("\nFinal evaluation:")
        for key, value in final_metrics.items():
            print(f"{key}: {value}")

        if smoke_test:
            print("\nSMOKE TEST ONLY — NOT FINAL RESULTS")

        save_history(
            [final_metrics],
            output_dir / "final_metrics.csv"
        )

        save_checkpoint(best_model_state, best_path)

        if run:
            run.summary.update(final_metrics)

            upload_checkpoint(
                run,
                output_dir,
                args.epochs,
                args.artifact_name,
                final=True
            )

    finally:
        if run:
            run.finish()


if __name__ == "__main__":
    main()
