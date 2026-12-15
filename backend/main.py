"""AgriGuard local image-classification API."""
from __future__ import annotations

import json
import hashlib
from uuid import UUID
from fastapi import Header
from backend import history
from PIL import ImageStat
from threading import Lock

inference_lock = Lock()
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_BYTES = 8 * 1024 * 1024
THRESHOLD = 0.55  # provisional: no calibrated operating threshold in model artifacts


def _load_model(path: Path, labels: list[str]):
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(labels))
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["architecture"] != "mobilenet_v3_small" or checkpoint.get("labels", checkpoint.get("class_names")) != labels:
        raise RuntimeError(f"Checkpoint architecture or label order mismatch in {path}")
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint)) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    if DEVICE.type == "cpu":
        torch.set_num_threads(2)
    history.init()
    disease_dir = ROOT / "ML/dataset/models/experimental_v1"
    pest_dir = ROOT / "ML/pest/models"
    disease_meta = json.loads((disease_dir / "model_metadata.json").read_text(encoding="utf-8"))
    disease_labels = disease_meta["labels"]
    pest_config = json.loads((pest_dir / "inference_config.json").read_text(encoding="utf-8"))
    app.state.models = {
        "disease": _load_model(disease_dir / "best.pt", disease_labels),
        "pest": _load_model(pest_dir / "best.pt", pest_config["class_names"]),
    }
    app.state.labels = {"disease": disease_labels, "pest": pest_config["class_names"]}
    app.state.device = DEVICE
    yield
    app.state.models.clear()


app = FastAPI(title="AgriGuard API", lifespan=lifespan)
app.include_router(history.router)
app.include_router(history.community)
DISEASE_TRANSFORM = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
PEST_TRANSFORM = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


@app.get("/health")
def health():
    ready = hasattr(app.state, "models") and len(app.state.models) == 2
    return {"status": "ok" if ready else "unavailable", "models_loaded": ready, "device": str(DEVICE)}


@app.post("/analyze")
def analyze(image: UploadFile = File(...), crop: str = Form("Unknown"), mode: str = Form("disease"),
            x_installation_id: UUID | None = Header(None), request_id: UUID | None = Form(None)):
    if (x_installation_id is None) != (request_id is None):
        raise HTTPException(400, "Provide both installation and request IDs.")
    if mode not in {"disease", "pest"}:
        raise HTTPException(400, "mode must be 'disease' or 'pest'.")
    data = image.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "Image is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is too large (max 8 MB).")
    with inference_lock:
        result = classify(data, image.content_type, crop, mode)
    if x_installation_id:
        result["scan_id"] = history.save(x_installation_id, request_id, result, hashlib.sha256(data).hexdigest())
    return result


def classify(data, content_type, crop, mode):
    try:
        from io import BytesIO
        with Image.open(BytesIO(data)) as opened:
            if opened.format not in {"JPEG", "PNG", "WEBP"} or content_type != Image.MIME.get(opened.format):
                raise HTTPException(415, "Use JPEG, PNG or WebP with the correct content type.")
            if opened.width * opened.height > 20000000 or max(opened.size) > 8192:
                raise HTTPException(413, "Image dimensions are too large.")
            if min(opened.size) < 32 or max(opened.size) > 10 * min(opened.size):
                raise HTTPException(400, "Use a larger, less elongated photograph.")
            transparent = "transparency" in opened.info or "A" in opened.getbands()
            pil = ImageOps.exif_transpose(opened).convert("RGB")
            pil.load()
    except Image.DecompressionBombError:
        raise HTTPException(413, "Image dimensions are too large.")
    except (SyntaxError, UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "Uploaded file is not a valid image.")

    labels = app.state.labels[mode]
    crop_key = crop.strip().casefold()
    supported = sorted({label.split(" - ", 1)[0] for label in labels})
    if crop_key not in {"", "unknown", "all"} and crop_key not in {c.casefold() for c in supported}:
        raise HTTPException(400, f"Unsupported crop for {mode}; supported crops: {', '.join(supported)}")
    transform = DISEASE_TRANSFORM if mode == "disease" else PEST_TRANSFORM
    with torch.inference_mode():
        probabilities = torch.softmax(app.state.models[mode](transform(pil).unsqueeze(0).to(DEVICE)), dim=1)[0].cpu()
    global_index = int(probabilities.argmax())
    global_label = labels[global_index]
    confidence = float(probabilities[global_index])
    candidates = [i for i, label in enumerate(labels) if crop_key in {"", "unknown", "all"} or label.split(" - ", 1)[0].casefold() == crop_key]
    if not candidates:
        raise HTTPException(400, f"No classes for crop {crop} in {mode} mode.")
    selected = max(candidates, key=lambda i: float(probabilities[i]))
    predicted = labels[selected]
    is_healthy = predicted.casefold().endswith(" - healthy")
    score = float(probabilities[selected])
    reasons = []
    if transparent:
        reasons.append("This image includes a transparency channel. Use an original photograph.")
    if selected != global_index:
        reasons.append("The strongest prediction belongs to a different crop.")
    if score < THRESHOLD:
        reasons.append("The model score is low.")
    if max(ImageStat.Stat(pil.resize((64, 64))).stddev) < 5:
        reasons.append("The image has very little visible detail.")
    if reasons:
        advice = reasons + ["Check the crop and scan mode. Retake a clear close-up in daylight."]
    elif mode == "pest":
        advice = ["Inspect nearby plants and photograph the insect from another angle."]
    elif is_healthy:
        advice = ["Keep monitoring the plant for new symptoms."]
    else:
        advice = ["Check nearby leaves for similar symptoms and document any spread."]
    advice.append("Confirm with a local agricultural expert before treatment.")
    return {
        "is_mock": False, "mode": mode, "status": "uncertain" if reasons else "ok",
        "crop": predicted.split(" - ", 1)[0], "disease": predicted.split(" - ", 1)[1],
        "confidence": score, "symptoms": [], "advice": advice,
        "disclaimer": "Model scores cannot confirm a diagnosis. Unrelated images may be misclassified.",
        "global_prediction": global_label, "global_confidence": confidence,
    }
