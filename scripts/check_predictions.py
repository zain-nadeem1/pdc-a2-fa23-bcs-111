"""Run a 200-image serving check inside Kaggle with Food-101 attached."""
import argparse
import random
from pathlib import Path

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app_url", help="Public serving URL, without /accuracy")
    parser.add_argument("test_file", type=Path, help="This assignment's generated test.txt")
    parser.add_argument("--seed", type=int, default=841652947)
    args = parser.parse_args()

    classes_files = list(Path("/kaggle/input").rglob("classes.txt"))
    food_roots = [path.parent.parent for path in classes_files
                  if (path.parent.parent / "images").is_dir()]
    if len(food_roots) != 1:
        parser.error("Attach the Food-101 dataset to this Kaggle notebook")
    image_dir = food_roots[0] / "images"
    classes = set((food_roots[0] / "meta/classes.txt").read_text().split())
    ids = args.test_file.read_text().splitlines()
    if len(ids) != 20_200 or len(set(ids)) != 20_200:
        parser.error("Provide the personal 20,200-image test.txt from the initial run")

    results = random.Random(args.seed).sample(ids, 200)
    base = args.app_url.rstrip("/")
    with requests.Session() as http:
        reply = http.get(f"{base}/accuracy", timeout=20)
        reply.raise_for_status()
        metrics = reply.json()
        if metrics["student_id"] != "FA23-BCS-111":
            raise ValueError("Wrong serving endpoint")
        correct = 0
        for image_id in results:
            image = image_dir / f"{image_id}.jpg"
            with image.open("rb") as handle:
                response = http.post(f"{base}/predict",
                                     files={"image": (image.name, handle, "image/jpeg")}, timeout=30)
            response.raise_for_status()
            prediction = response.json()
            if set(prediction) != {"label", "confidence"} or prediction["label"] not in classes:
                raise ValueError(f"Unexpected prediction response: {prediction}")
            if not 0 <= prediction["confidence"] <= 1:
                raise ValueError(f"Invalid confidence: {prediction}")
            correct += prediction["label"] == image_id.split("/")[0]
        final = http.get(f"{base}/accuracy", timeout=20)
        final.raise_for_status()
        if final.json() != metrics:
            raise RuntimeError("Model changed during the check; run the sample again")

    accuracy = correct / len(results)
    delta = abs(accuracy - metrics["accuracy"])
    print(f"{metrics['model_version']} | {correct}/200 = {accuracy:.4f} | "
          f"reported {metrics['accuracy']:.4f} | gap {delta * 100:.2f} percentage points")
    if accuracy < 0.65 or delta > 0.08000001:
        raise SystemExit("Sample missed the grading targets")


if __name__ == "__main__":
    main()
