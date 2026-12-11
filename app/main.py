"""CPU inference with preprocessing identical to the Kaggle test split."""
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageFile
from torchvision import transforms
from torchvision.models import resnet50

ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", "/opt/food101/artifacts"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ImageFile.LOAD_TRUNCATED_IMAGES = True


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text())
    checkpoint = torch.load(ARTIFACTS / "model.pt", map_location="cpu", weights_only=True)
    if metrics != checkpoint["metrics"]:
        raise RuntimeError("metrics.json does not match the packaged checkpoint")
    classes = checkpoint["classes"]
    if len(classes) != 101 or len(set(classes)) != 101:
        raise RuntimeError("Invalid Food-101 class mapping")

    model = resnet50(weights=None, num_classes=len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    app.state.model = model.eval()
    app.state.classes = classes
    app.state.metrics = metrics
    app.state.preprocess = transforms.Compose([
        transforms.Resize(checkpoint["resize_size"]),
        transforms.CenterCrop(checkpoint["image_size"]),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    yield


app = FastAPI(title="Food-101 | FA23-BCS-111", lifespan=lifespan)


@app.get("/accuracy")
def accuracy():
    return app.state.metrics


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    payload = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MiB")
    try:
        with Image.open(io.BytesIO(payload)) as uploaded:
            tensor = app.state.preprocess(uploaded.convert("RGB")).unsqueeze(0)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Could not decode image") from exc

    with torch.inference_mode():
        confidence, index = app.state.model(tensor).softmax(dim=1)[0].max(dim=0)
    return {"label": app.state.classes[index.item()], "confidence": confidence.item()}
