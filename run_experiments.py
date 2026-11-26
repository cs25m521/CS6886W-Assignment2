import argparse
import csv
import hashlib
import json
import subprocess
import sys

from pathlib import Path


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", required=True)

    parser.add_argument("--data-root", default=None)

    parser.add_argument("--batch-size", type=int, default=128)

    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument("--device", default="auto")

    parser.add_argument("--width-mult", type=float, default=1.0)

    parser.add_argument("--dropout", type=float, default=0.2)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--val-size", type=int, default=5000)

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test"
    )

    parser.add_argument("--max-batches", type=int, default=None)

    parser.add_argument(
        "--output-dir",
        default="results/compression"
    )

    parser.add_argument("--wandb", action="store_true")

    parser.add_argument("--resume", action="store_true")

    return parser.parse_args()


def checkpoint_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def save_summary(results, output_dir):

    if not results:
        return

    fields = list(dict.fromkeys(
        key
        for result in results
        for key in result
    ))

    temporary_file = output_dir / "summary.tmp"

    with open(temporary_file, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(results)

    temporary_file.replace(
        output_dir / "experiment_summary.csv"
    )


def main():

    args = parse_args()

    output_dir = Path(args.output_dir)

    split_dir = output_dir / args.split

    split_dir.mkdir(parents=True, exist_ok=True)

    # Verify that resumed experiments use the same settings.
    manifest = {
        key: value
        for key, value in vars(args).items()
        if key not in ("resume", "checkpoint", "output_dir")
    }

    manifest["checkpoint_sha256"] = checkpoint_hash(
        args.checkpoint
    )

    manifest_file = split_dir / "experiment_config.json"

    if args.resume:

        if not manifest_file.exists():
            raise RuntimeError("No previous experiment manifest")

        with open(manifest_file) as f:
            previous_manifest = json.load(f)

        if previous_manifest != manifest:
            raise RuntimeError(
                "Experiment settings changed. "
                "Use a new output directory."
            )

    else:

        with open(manifest_file, "w") as f:
            json.dump(manifest, f, indent=4)

    configurations = [
        (32, 32),

        (8, 8),
        (8, 4),
        (4, 8),

        (4, 4),
        (8, 2),
        (2, 8),

        (4, 2),
        (2, 4),
        (2, 2)
    ]

    baseline_accuracy = None

    results = []

    smoke_test = args.max_batches is not None

    for index, (wbits, abits) in enumerate(
        configurations, start=1
    ):

        run_name = f"W{wbits}_A{abits}"

        directory_name = (
            f"smoke_{run_name}"
            if smoke_test else run_name
        )

        metrics_file = (
            split_dir
            / directory_name
            / "metrics.json"
        )

        print(
            f"\nExperiment {index}/{len(configurations)}: "
            f"{run_name}",
            flush=True
        )

        if args.resume and metrics_file.exists():

            print("Loading completed experiment")

        else:

            # Remove stale completion marker before rerunning.
            metrics_file.unlink(missing_ok=True)

            command = [
                sys.executable,
                "evaluate_compression.py",

                "--checkpoint", args.checkpoint,

                "--weight-bits", str(wbits),

                "--activation-bits", str(abits),

                "--batch-size", str(args.batch_size),

                "--num-workers", str(args.num_workers),

                "--width-mult", str(args.width_mult),

                "--dropout", str(args.dropout),

                "--seed", str(args.seed),

                "--val-size", str(args.val_size),

                "--split", args.split,

                "--device", args.device,

                "--output-dir", str(output_dir),

                "--run-name", run_name
            ]

            if args.data_root is not None:

                command.extend([
                    "--data-root", args.data_root
                ])

            if args.max_batches is not None:

                command.extend([
                    "--max-batches",
                    str(args.max_batches)
                ])

            if baseline_accuracy is not None:

                command.extend([
                    "--baseline-accuracy",
                    str(baseline_accuracy)
                ])

            if args.wandb:

                command.append("--wandb")

            subprocess.run(
                command,
                check=True
            )

        with open(metrics_file) as f:

            metrics = json.load(f)

        if wbits == 32 and abits == 32:

            baseline_accuracy = metrics["accuracy"]

        metrics["baseline_accuracy"] = baseline_accuracy

        metrics["accuracy_drop_pp"] = (
            baseline_accuracy
            - metrics["accuracy"]
        )

        results.append(metrics)

        save_summary(results, split_dir)

    print("\nAll experiments completed.")

    print(
        "Summary:",
        split_dir / "experiment_summary.csv"
    )


if __name__ == "__main__":
    main()
