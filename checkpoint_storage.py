import wandb
from pathlib import Path


def upload_checkpoint(
    run,
    output_dir,
    epoch,
    artifact_name,
    final=False
):
    """Upload training checkpoints to persistent W&B storage."""

    output_dir = Path(output_dir)

    artifact = wandb.Artifact(
        name=artifact_name,
        type="model",
        metadata={
            "epoch": epoch,
            "final": final
        }
    )

    files = [
        ("checkpoints/latest.pth", "latest.pth"),
        ("checkpoints/best.pth", "best.pth"),
        ("history.csv", "history.csv"),
        ("final_metrics.csv", "final_metrics.csv")
    ]

    for relative_path, artifact_path in files:

        path = output_dir / relative_path

        if path.exists():
            artifact.add_file(
                str(path),
                name=artifact_path
            )

    aliases = ["latest", f"epoch-{epoch}"]

    if final:
        aliases.append("final")

    logged = run.log_artifact(
        artifact,
        aliases=aliases
    )

    logged.wait()

    print(
        f"Persistent checkpoint uploaded: epoch {epoch}",
        flush=True
    )
