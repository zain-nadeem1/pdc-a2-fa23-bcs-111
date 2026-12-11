"""Prepare Kaggle inputs and validate candidate and deployed metrics."""
import argparse
import json
import math
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/FA23-BCS-111.json"
FIELDS = {"accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def stage(kind, folder, dataset, *, version, batch, model):
    folder.mkdir(parents=True, exist_ok=False)
    title = "FA23 BCS 111 Food101 Batches" if kind == "batch" else "FA23 BCS 111 Food101 Checkpoint"
    write_json(folder / "dataset-metadata.json", {
        "title": title,
        "id": dataset,
        "licenses": [{"name": "CC0-1.0"}],
    })
    if kind == "batch":
        shutil.copyfile(CONFIG, folder / "pdc-config.json")
        shutil.copyfile(ROOT / "split.py", folder / "pdc-split.txt")
        shutil.copyfile(ROOT / "kaggle/train.py", folder / "pdc-train.txt")
        if batch:
            if not re.fullmatch(r"batch_[A-Za-z0-9_-]+\.csv", batch.name):
                raise ValueError(f"Invalid batch filename: {batch}")
            shutil.copyfile(batch, folder / batch.name)
        write_json(folder / "pdc-run.json", {
            "batch_file": batch.name if batch else None,
            "model_version": version,
        })
    else:
        write_json(folder / "pdc-checkpoint.json", {"model_version": version if model else None})
        if model:
            if model.stat().st_size == 0:
                raise ValueError("Empty checkpoint")
            shutil.copyfile(model, folder / "model.pt")


def metrics(path):
    fields = json.loads(path.read_text())
    if set(fields) != FIELDS or fields["student_id"] != json.loads(CONFIG.read_text())["student_id"]:
        raise ValueError(f"Unexpected metrics schema or student ID in {path}")
    if type(fields["accuracy"]) not in (int, float) or not 0 <= fields["accuracy"] <= 1:
        raise ValueError(f"Accuracy must be a fraction in {path}")
    minutes = fields["train_minutes"]
    if fields["gpus"] != 2 or type(minutes) not in (int, float) or not math.isfinite(minutes) or minutes <= 0:
        raise ValueError(f"Invalid first training run metadata in {path}")
    if not re.fullmatch(r"build-[0-9]+", fields["model_version"]):
        raise ValueError(f"Invalid model version in {path}")
    return fields


def compare(candidate_path, current_path, version, batch):
    candidate = metrics(candidate_path)
    if (candidate["model_version"], candidate["trained_on_batch"]) != (version, batch):
        raise ValueError(f"Candidate is from the wrong Kaggle run: {candidate}")
    current_accuracy = 0.0
    if current_path.is_file():
        current = metrics(current_path)
        if (current["gpus"], current["train_minutes"]) != (candidate["gpus"], candidate["train_minutes"]):
            raise ValueError("Candidate changed the first full training run metadata")
        if current["model_version"] == version:
            raise ValueError(f"Build tag {version} already serves a model")
        current_accuracy = current["accuracy"]
    print(f"Served accuracy: {current_accuracy:.8f}, candidate: {candidate['accuracy']:.8f}")
    print("accept" if candidate["accuracy"] > current_accuracy else "reject")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage")
    staging.add_argument("kind", choices=("batch", "checkpoint"))
    staging.add_argument("folder", type=Path)
    staging.add_argument("dataset")
    staging.add_argument("--version", required=True)
    staging.add_argument("--batch", type=Path)
    staging.add_argument("--model", type=Path)
    comparison = commands.add_parser("compare")
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("current", type=Path)
    comparison.add_argument("version")
    comparison.add_argument("batch")
    verification = commands.add_parser("verify")
    verification.add_argument("expected", type=Path)
    verification.add_argument("actual", type=Path)
    args = parser.parse_args()
    if args.command == "stage":
        stage(args.kind, args.folder, args.dataset,
              version=args.version, batch=args.batch, model=args.model)
    elif args.command == "compare":
        compare(args.candidate, args.current, args.version, args.batch)
    elif metrics(args.expected) != metrics(args.actual):
        raise ValueError("Live metrics differ from the image's packaged metrics")


if __name__ == "__main__":
    main()
