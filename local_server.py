from __future__ import annotations

import io
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = BASE_DIR / "public"
INDEX_HTML = PUBLIC_DIR / "index.html"
WEIGHTS_PATH = BASE_DIR / "experiment_2_weights" / "best.pt"
HISTORY_DIR = BASE_DIR / ".siteguard_history"
IMAGES_DIR = HISTORY_DIR / "images"
RECORDS_FILE = HISTORY_DIR / "analyses.json"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB

app = FastAPI(
    title="SiteGuard — Construction PPE Detection API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model_lock = threading.Lock()
_history_lock = threading.Lock()
_model: Any = None
_model_error: str | None = None
_model_device: str = "cuda:0" if torch.cuda.is_available() else "cpu"


def _ensure_dirs() -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    if not RECORDS_FILE.exists():
        RECORDS_FILE.write_text("[]", encoding="utf-8")


def _load_records() -> list[dict[str, Any]]:
    _ensure_dirs()
    try:
        data = json.loads(RECORDS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_records(records: list[dict[str, Any]]) -> None:
    _ensure_dirs()
    RECORDS_FILE.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_model() -> Any:
    """Lazy-load and cache the YOLOv8n model from experiment_2_weights/best.pt."""
    global _model, _model_error
    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model
        if not WEIGHTS_PATH.exists():
            _model_error = f"Model weights not found at {WEIGHTS_PATH}"
            raise RuntimeError(_model_error)
        try:
            from ultralytics import YOLO

            loaded = YOLO(str(WEIGHTS_PATH))
            _model = loaded
            _model_error = None
            return _model
        except Exception as exc:
            _model_error = str(exc)
            raise RuntimeError(f"Failed to load YOLOv8n weights: {exc}") from exc


@app.on_event("startup")
def on_startup() -> None:
    _ensure_dirs()
    try:
        get_model()
    except Exception:
        # Surface status gracefully via /api/model/status instead of crashing server boot
        pass


@app.get("/")
def serve_frontend() -> FileResponse:
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(INDEX_HTML)


@app.get("/api/model/status")
def model_status() -> JSONResponse:
    try:
        model = get_model()
        names = {str(k): str(v) for k, v in getattr(model, "names", {}).items()}
        return JSONResponse(
            {
                "status": "loaded",
                "modelName": "YOLOv8n",
                "experiment": "Experiment 2 · 15 Epochs",
                "weightsPath": str(WEIGHTS_PATH.relative_to(BASE_DIR)).replace("\\", "/"),
                "device": _model_device,
                "persistence": "server",
                "numClasses": len(names) if names else 12,
                "classNames": names,
            }
        )
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "modelName": "YOLOv8n",
                "experiment": "Experiment 2 · 15 Epochs",
                "error": str(exc),
            },
        )


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _summarize_detections(detections: list[dict[str, Any]]) -> dict[str, int]:
    ppe_classes = {"helmet", "gloves", "vest", "boots", "goggles"}
    violation_classes = {"no_helmet", "no_goggle", "no_gloves", "no_boots", "no_vest"}
    site_classes = {"Person", "forklift"}

    ppe = sum(1 for d in detections if d["className"] in ppe_classes)
    violation = sum(1 for d in detections if d["className"] in violation_classes)
    site = sum(1 for d in detections if d["className"] in site_classes)
    person = sum(1 for d in detections if d["className"] == "Person")
    return {
        "total": len(detections),
        "ppe": ppe,
        "violation": violation,
        "site": site,
        "person": person,
    }


@app.post("/api/detections/image")
async def detect_image(
    file: UploadFile = File(...),
    confidenceThreshold: float = Form(0.25),
) -> JSONResponse:
    # Validate threshold cleanly
    try:
        conf_threshold = float(confidenceThreshold)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid confidenceThreshold value.")
    conf_threshold = max(0.01, min(0.99, conf_threshold))

    filename = file.filename or "uploaded_image.jpg"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS and file.content_type not in {
        "image/jpeg",
        "image/png",
        "image/webp",
    }:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a .jpg, .jpeg, .png, or .webp image.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File exceeds 25 MB limit.")

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        # Normalize EXIF rotation so model coordinates match browser rendering 1:1
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}")

    try:
        model = get_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    analysis_id = f"ana-{uuid.uuid4().hex[:12]}"
    saved_ext = ".png" if ext == ".png" else ".jpg"
    saved_image_path = IMAGES_DIR / f"{analysis_id}{saved_ext}"
    _ensure_dirs()
    pil_img.save(saved_image_path, format="PNG" if saved_ext == ".png" else "JPEG", quality=95)

    t0 = time.perf_counter()
    with _model_lock:
        results = model.predict(
            source=pil_img,
            conf=conf_threshold,
            imgsz=640,
            device=_model_device,
            verbose=False,
        )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    detections: list[dict[str, Any]] = []
    if results:
        res = results[0]
        names = getattr(res, "names", None) or getattr(model, "names", {})
        boxes = getattr(res, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            xyxyn_list = boxes.xyxyn.cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            cls_list = boxes.cls.cpu().tolist()

            for idx, (xyxy, score, cls_idx) in enumerate(zip(xyxyn_list, conf_list, cls_list), start=1):
                x1, y1, x2, y2 = xyxy
                bx = _clamp01(x1)
                by = _clamp01(y1)
                bw = _clamp01(x2 - x1)
                bh = _clamp01(y2 - y1)
                class_id = int(cls_idx)
                class_name = str(names.get(class_id, class_id))

                detections.append(
                    {
                        "id": f"{analysis_id}-det-{idx}",
                        "classId": class_id,
                        "className": class_name,
                        "confidence": round(float(score), 4),
                        "boundingBox": {
                            "x": round(bx, 6),
                            "y": round(by, 6),
                            "width": round(bw, 6),
                            "height": round(bh, 6),
                        },
                    }
                )

    media_url = f"/api/media/{analysis_id}"
    record: dict[str, Any] = {
        "analysisId": analysis_id,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "isDemo": False,
        "source": {
            "fileName": filename,
            "mediaType": "image",
            "width": pil_img.width,
            "height": pil_img.height,
        },
        "model": {
            "name": "YOLOv8n",
            "experiment": "15-epochs",
            "device": _model_device,
            "inferenceTimeMs": elapsed_ms,
        },
        "settings": {
            "confidenceThreshold": conf_threshold,
        },
        "summary": _summarize_detections(detections),
        "detections": detections,
        "media": {
            "originalUrl": media_url,
            "annotatedUrl": media_url,
            "imageFile": saved_image_path.name,
        },
    }

    with _history_lock:
        records = _load_records()
        records.insert(0, record)
        # Keep the latest 50 records to avoid unbounded disk growth
        records = records[:50]
        _save_records(records)

    return JSONResponse(record)


@app.get("/api/media/{analysis_id}")
def get_analysis_media(analysis_id: str) -> FileResponse:
    # Sanitize analysis_id to prevent path traversal
    safe_id = "".join(ch for ch in analysis_id if ch.isalnum() or ch in {"-", "_"})
    for ext in (".jpg", ".png"):
        candidate = IMAGES_DIR / f"{safe_id}{ext}"
        if candidate.exists():
            return FileResponse(candidate)
    raise HTTPException(status_code=404, detail="Media file not found.")


@app.get("/api/analyses")
def list_analyses() -> JSONResponse:
    with _history_lock:
        records = _load_records()
    return JSONResponse({"analyses": records})


@app.get("/api/analyses/{analysis_id}")
def get_analysis(analysis_id: str) -> JSONResponse:
    with _history_lock:
        records = _load_records()
    for rec in records:
        if rec.get("analysisId") == analysis_id:
            return JSONResponse(rec)
    raise HTTPException(status_code=404, detail="Analysis record not found.")


@app.delete("/api/analyses/{analysis_id}")
def delete_analysis(analysis_id: str) -> JSONResponse:
    with _history_lock:
        records = _load_records()
        remaining = [r for r in records if r.get("analysisId") != analysis_id]
        if len(remaining) == len(records):
            raise HTTPException(status_code=404, detail="Analysis record not found.")
        _save_records(remaining)

    safe_id = "".join(ch for ch in analysis_id if ch.isalnum() or ch in {"-", "_"})
    for ext in (".jpg", ".png"):
        candidate = IMAGES_DIR / f"{safe_id}{ext}"
        if candidate.exists():
            candidate.unlink(missing_ok=True)
    return JSONResponse({"deleted": True, "analysisId": analysis_id})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("local_server:app", host="127.0.0.1", port=8000, reload=False)
