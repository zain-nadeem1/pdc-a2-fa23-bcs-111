"""Kaggle entry point for initial training, benchmarking, and retraining."""
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image, ImageFile
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
IMAGE_SIZE = 160
RESIZE_SIZE = 182
GLOBAL_BATCH = 128
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
ImageFile.LOAD_TRUNCATED_IMAGES = True


def unique_file(root, filename):
    paths = list(root.rglob(filename))
    if len(paths) != 1:
        raise RuntimeError(f"Expected exactly one {filename} under {root}, got {paths}")
    return paths[0]


def read_json(path):
    return json.loads(path.read_text())


def split_rows(path):
    return [(image_id, image_id.split("/")[0]) for image_id in path.read_text().splitlines()]


def read_batch(path, classes, test_ids, image_dir):
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["image_id", "label"]:
            raise ValueError("Batch CSV must have columns image_id,label")
        for row in reader:
            image_id = (row["image_id"] or "").strip()
            label = (row["label"] or "").strip()
            if None in row or not re.fullmatch(r"[a-z0-9_]+/[0-9]+", image_id):
                raise ValueError(f"Invalid image ID on CSV line {reader.line_num}: {image_id!r}")
            if label not in classes or not (image_dir / f"{image_id}.jpg").is_file():
                raise ValueError(f"Unknown label or missing image on CSV line {reader.line_num}")
            if image_id in test_ids:
                raise ValueError(f"Batch contains a held-out test image: {image_id}")
            if image_id in rows and rows[image_id] != label:
                raise ValueError(f"Conflicting labels for {image_id}")
            rows[image_id] = label
    if not rows:
        raise ValueError("Batch is empty")
    return list(rows.items())


class FoodImages(Dataset):
    def __init__(self, image_dir, rows, classes, training):
        indices = {label: index for index, label in enumerate(classes)}
        self.samples = [(image_dir / f"{key}.jpg", indices[label]) for key, label in rows]
        if training:
            spatial = [
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.60, 1.0)),
                transforms.RandomHorizontalFlip(),
            ]
        else:
            spatial = [transforms.Resize(RESIZE_SIZE), transforms.CenterCrop(IMAGE_SIZE)]
        self.transform = transforms.Compose(
            [*spatial, transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), target


def data_loader(dataset, batch_size, workers, sampler=None):
    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, num_workers=workers,
        pin_memory=True, persistent_workers=True, multiprocessing_context="spawn",
    )


def timing_barrier(device, world_size):
    torch.cuda.synchronize(device)
    if world_size > 1:
        dist.barrier()


def run_worker(rank, world_size, rendezvous, job, mode):
    torch.set_num_threads(1)
    torch.manual_seed(job["seed"] + rank)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    if world_size > 1:
        dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=world_size)

    try:
        base = job["checkpoint"]
        previous = torch.load(base, map_location="cpu", weights_only=True) if base else None
        if previous and (
            previous["classes"] != job["classes"]
            or previous["metrics"]["student_id"] != job["student_id"]
            or previous["metrics"]["gpus"] != 2
            or previous["image_size"] != IMAGE_SIZE
            or previous["resize_size"] != RESIZE_SIZE
        ):
            raise ValueError("Checkpoint configuration does not match this assignment run")

        weights = ResNet50_Weights.IMAGENET1K_V2 if rank == 0 and not previous else None
        model = resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, len(job["classes"]))
        if previous:
            model.load_state_dict(previous["state_dict"])
            first_metrics = previous["metrics"]
            del previous
        model.to(device=device, memory_format=torch.channels_last)
        parallel_model = DistributedDataParallel(model, device_ids=[rank]) if world_size > 1 else model

        dataset = FoodImages(job["image_dir"], job["train_rows"], job["classes"], training=True)
        sampler = DistributedSampler(dataset, world_size, rank, seed=job["seed"])
        workers = min(2, max(1, len(os.sched_getaffinity(0)) // world_size))
        loader = data_loader(dataset, GLOBAL_BATCH // world_size, workers, sampler)
        epochs = 1 if mode == "benchmark" else job["epochs"]
        learning_rate = 0.0001 if base else 0.0004
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=learning_rate * 0.05
        )
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.03)
        scaler = torch.amp.GradScaler("cuda")

        timing_barrier(device, world_size)
        training_started = time.perf_counter()
        for epoch in range(epochs):
            sampler.set_epoch(epoch)
            parallel_model.train()
            started = time.perf_counter()
            total_loss = torch.zeros((), device=device)
            for images, labels in loader:
                images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = loss_fn(parallel_model(images), labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.detach()
            scheduler.step()
            timing_barrier(device, world_size)
            if rank == 0:
                print(f"{mode}: {world_size} GPU(s), epoch {epoch + 1}/{epochs}, "
                      f"{time.perf_counter() - started:.2f} s, "
                      f"rank-0 loss {total_loss.item() / len(loader):.4f}", flush=True)
        training_seconds = time.perf_counter() - training_started
        del loader

        if mode == "benchmark":
            if rank == 0:
                (OUTPUT / f"benchmark-{world_size}.json").write_text(json.dumps(training_seconds))
            return

        # Test shards have no padding, so every held-out example is scored exactly once.
        # Synchronize buffers once and bypass DDP during evaluation of unequal shards.
        if world_size > 1:
            for buffer in model.buffers():
                dist.broadcast(buffer, src=0)
        evaluation = FoodImages(
            job["image_dir"], job["test_rows"][rank::world_size],
            job["classes"], training=False,
        )
        scores = torch.zeros(2, dtype=torch.int64, device=device)
        model.eval()
        with torch.inference_mode():
            for images, labels in data_loader(evaluation, GLOBAL_BATCH // world_size, workers):
                images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
                labels = labels.to(device, non_blocking=True)
                scores[0] += (model(images).argmax(dim=1) == labels).sum()
                scores[1] += labels.numel()
        if world_size > 1:
            dist.all_reduce(scores, op=dist.ReduceOp.SUM)
        if rank == 0:
            correct, count = scores.tolist()
            assert count == len(job["test_rows"]), (count, len(job["test_rows"]))
            metrics = {
                "accuracy": correct / count,
                "model_version": job["version"],
                "trained_on_batch": job["batch"],
                "gpus": first_metrics["gpus"] if base else world_size,
                "train_minutes": first_metrics["train_minutes"] if base else round(training_seconds / 60, 4),
                "student_id": job["student_id"],
            }
            torch.save(
                {
                    "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
                    "classes": job["classes"],
                    "image_size": IMAGE_SIZE,
                    "resize_size": RESIZE_SIZE,
                    "metrics": metrics,
                },
                OUTPUT / "model.pt",
            )
            (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
            print(f"Test top-1: {correct}/{count} = {metrics['accuracy']:.6f}", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def launch(job, mode, world_size):
    with tempfile.TemporaryDirectory(prefix="pdc-ddp-") as staging:
        rendezvous = (Path(staging) / "store").as_uri()
        mp.spawn(run_worker, args=(world_size, rendezvous, job, mode),
                 nprocs=world_size, join=True)


def main():
    gpu_count = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    print(f"GPU count: {gpu_count} | devices: {gpu_names}", flush=True)
    if gpu_count != 2 or any("T4" not in name for name in gpu_names):
        raise RuntimeError("Select GPU T4 x2 for the Kaggle run")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    batch_dir = unique_file(INPUT, "pdc-run.json").parent
    run = read_json(batch_dir / "pdc-run.json")
    config_path = batch_dir / "pdc-config.json"
    config = read_json(config_path)
    checkpoint_dir = unique_file(INPUT, "pdc-checkpoint.json").parent
    checkpoint = checkpoint_dir / "model.pt"
    base = checkpoint if checkpoint.is_file() else None
    if bool(base) != bool(run["batch_file"]):
        raise ValueError("Initial training needs an empty checkpoint and no batch. Retraining needs both.")

    food_dir = unique_file(INPUT, "classes.txt").parent.parent
    image_dir = food_dir / "images"
    classes = sorted((food_dir / "meta/classes.txt").read_text().split())
    if len(classes) != 101 or len(set(classes)) != 101 or not image_dir.is_dir():
        raise RuntimeError("Expected Food-101 with meta/ and images/")
    subprocess.run(
        [sys.executable, str(batch_dir / "pdc-split.txt"), str(config_path), str(food_dir), "."],
        cwd=OUTPUT, check=True,
    )
    train_rows = split_rows(OUTPUT / "train.txt")
    test_rows = split_rows(OUTPUT / "test.txt")
    train_ids = {key for key, _ in train_rows}
    test_ids = {key for key, _ in test_rows}
    if len(train_rows) != 70_700 or len(test_rows) != 20_200:
        raise ValueError("Unexpected split sizes")
    if len(train_ids) != len(train_rows) or len(test_ids) != len(test_rows) or train_ids & test_ids:
        raise ValueError("Invalid split: repeated or overlapping image IDs")

    batch_name = "none"
    batch_count = 0
    replay_count = 0
    if base:
        filename = run["batch_file"]
        if not re.fullmatch(r"batch_[a-zA-Z0-9_-]+\.csv", filename):
            raise ValueError(f"Invalid batch filename {filename}")
        batch_rows = read_batch(batch_dir / filename, set(classes), test_ids, image_dir)
        batch_ids = {key for key, _ in batch_rows}
        replay_candidates = [row for row in train_rows if row[0] not in batch_ids]
        randomizer = random.Random(f"{config['seed']}:{run['model_version']}")
        replay = randomizer.sample(replay_candidates, 30_000)
        train_rows = batch_rows + replay
        batch_name = Path(filename).stem
        batch_count, replay_count = len(batch_rows), len(replay)
    else:
        # Download once before timing either benchmark.
        ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=True, check_hash=True)

    job = {
        "checkpoint": base,
        "student_id": config["student_id"],
        "seed": config["seed"],
        "classes": classes,
        "image_dir": image_dir,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "epochs": 5 if base else 16,
        "version": run["model_version"],
        "batch": batch_name,
    }
    print(f"Run {job['version']} | train {len(train_rows)} | test {len(test_rows)} | "
          f"batch {batch_name}: {batch_count} rows | rehearsal: {replay_count}", flush=True)
    benchmarks = {}
    if not base:
        for count in (1, 2):
            launch(job, "benchmark", count)
            path = OUTPUT / f"benchmark-{count}.json"
            benchmarks[f"epoch_{count}_gpu_seconds"] = round(read_json(path), 3)
            path.unlink()
        benchmarks["speedup"] = round(
            benchmarks["epoch_1_gpu_seconds"] / benchmarks["epoch_2_gpu_seconds"], 3
        )
        print(f"Epoch benchmarks: {benchmarks}", flush=True)

    started = time.perf_counter()
    launch(job, "train", 2)
    summary = {
        "mode": "retrain" if base else "initial",
        "train_and_test_minutes": round((time.perf_counter() - started) / 60, 4),
        "training_rows": len(train_rows),
        "test_rows": len(test_rows),
        "epochs": job["epochs"],
        **benchmarks,
    }
    print(f"Run summary: {summary}", flush=True)
    (OUTPUT / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    if globals().get("__file__") and Path(__file__).is_file():
        main()
    else:
        # Notebook execution can lack an importable __main__ for spawned CUDA workers.
        with tempfile.TemporaryDirectory(prefix="pdc-script-") as folder:
            script = Path(folder) / "train.py"
            shutil.copyfile(unique_file(INPUT, "pdc-train.txt"), script)
            subprocess.run([sys.executable, str(script)], check=True)
