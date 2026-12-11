from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent.parent
ONNX_WEIGHTS_PATH = BASE_DIR / "experiment_2_weights" / "best.onnx"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
INPUT_SIZE = 640
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 300

DEFAULT_CLASS_NAMES: dict[int, str] = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "Person",
    6: "no_helmet",
    7: "no_goggle",
    8: "no_gloves",
    9: "no_boots",
    10: "forklift",
    11: "no_vest",
}

app = FastAPI(
    title="SiteGuard — Construction PPE Detection API (Vercel ONNX)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_session_lock = threading.Lock()
_session: ort.InferenceSession | None = None
_input_name: str = "images"
_class_names: dict[int, str] = dict(DEFAULT_CLASS_NAMES)


def get_onnx_session() -> tuple[ort.InferenceSession, str, dict[int, str]]:
    global _session, _input_name, _class_names
    if _session is not None:
        return _session, _input_name, _class_names

    with _session_lock:
        if _session is not None:
            return _session, _input_name, _class_names
        if not ONNX_WEIGHTS_PATH.exists():
            raise RuntimeError(f"ONNX weights not found at {ONNX_WEIGHTS_PATH}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        sess = ort.InferenceSession(
            str(ONNX_WEIGHTS_PATH),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        _input_name = sess.get_inputs()[0].name

        meta = sess.get_modelmeta().custom_metadata_map or {}
        if "names" in meta:
            try:
                import ast

                parsed = ast.literal_eval(meta["names"])
                if isinstance(parsed, dict):
                    _class_names = {int(k): str(v) for k, v in parsed.items()}
            except Exception:
                pass

        _session = sess
        return _session, _input_name, _class_names


def _letterbox(pil_img: Image.Image, target_size: int = INPUT_SIZE) -> tuple[np.ndarray, float, int, int]:
    """Resize and pad image with stride-32 style Ultralytics letterbox."""
    orig_w, orig_h = pil_img.size
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    dw = (target_size - new_w) / 2.0
    dh = (target_size - new_h) / 2.0
    pad_left = int(round(dw - 0.1))
    pad_top = int(round(dh - 0.1))

    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    canvas.paste(resized, (pad_left, pad_top))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, 640, 640)
    return np.ascontiguousarray(tensor), scale, pad_left, pad_top


def _nms_per_class(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = IOU_THRESHOLD,
    max_det: int = MAX_DETECTIONS,
) -> list[int]:
    """Perform class-aware Non-Maximum Suppression in pure NumPy."""
    if len(boxes_xyxy) == 0:
        return []

    # Offset boxes by class_id so boxes of different classes never suppress each other
    max_wh = 7680.0
    offsets = class_ids.astype(np.float32)[:, None] * max_wh
    shifted = boxes_xyxy + offsets

    x1 = shifted[:, 0]
    y1 = shifted[:, 1]
    x2 = shifted[:, 2]
    y2 = shifted[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = scores.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[rest] - inter + 1e-6
        iou = inter / union

        order = rest[iou <= iou_threshold]

    return keep


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _summarize_detections(detections: list[dict[str, Any]]) -> dict[str, int]:
    ppe_classes = {"helmet", "gloves", "vest", "boots", "goggles"}
    violation_classes = {"no_helmet", "no_goggle", "no_gloves", "no_boots", "no_vest"}
    site_classes = {"Person", "forklift"}

    return {
        "total": len(detections),
        "ppe": sum(1 for d in detections if d["className"] in ppe_classes),
        "violation": sum(1 for d in detections if d["className"] in violation_classes),
        "site": sum(1 for d in detections if d["className"] in site_classes),
        "person": sum(1 for d in detections if d["className"] == "Person"),
    }


def _encode_preview_data_url(pil_img: Image.Image) -> str:
    """Encode an EXIF-normalized JPEG preview well under Vercel's 4.5 MB payload cap."""
    preview = pil_img.copy()
    max_dim = 1280
    if max(preview.size) > max_dim:
        preview.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=85, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@app.get("/api/model/status")
def model_status() -> JSONResponse:
    try:
        _, _, names = get_onnx_session()
        return JSONResponse(
            {
                "status": "loaded",
                "modelName": "YOLOv8n",
                "experiment": "Experiment 2 · 15 Epochs",
                "weightsPath": "experiment_2_weights/best.onnx",
                "runtime": "onnxruntime",
                "device": "cpu",
                "persistence": "stateless",
                "numClasses": len(names),
                "classNames": {str(k): v for k, v in names.items()},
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


@app.post("/api/detections/image")
async def detect_image(
    file: UploadFile = File(...),
    confidenceThreshold: float = Form(0.25),
) -> JSONResponse:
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
        raise HTTPException(status_code=400, detail="File exceeds 10 MB limit.")

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}")

    try:
        sess, input_name, names = get_onnx_session()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    orig_w, orig_h = pil_img.size
    tensor, scale, pad_left, pad_top = _letterbox(pil_img, INPUT_SIZE)

    t0 = time.perf_counter()
    outputs = sess.run(None, {input_name: tensor})
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # Output shape: (1, 4 + num_classes, 8400) -> (8400, 4 + num_classes)
    preds = np.squeeze(outputs[0], axis=0).T
    boxes_cxcywh = preds[:, :4]
    class_scores = preds[:, 4:]

    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(class_scores)), class_ids]

    mask = scores >= conf_threshold
    boxes_cxcywh = boxes_cxcywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    detections: list[dict[str, Any]] = []
    analysis_id = f"ana-{uuid.uuid4().hex[:12]}"

    if len(boxes_cxcywh) > 0:
        cx = boxes_cxcywh[:, 0]
        cy = boxes_cxcywh[:, 1]
        bw = boxes_cxcywh[:, 2]
        bh = boxes_cxcywh[:, 3]

        x1 = np.clip((cx - bw / 2.0 - pad_left) / scale, 0.0, float(orig_w))
        y1 = np.clip((cy - bh / 2.0 - pad_top) / scale, 0.0, float(orig_h))
        x2 = np.clip((cx + bw / 2.0 - pad_left) / scale, 0.0, float(orig_w))
        y2 = np.clip((cy + bh / 2.0 - pad_top) / scale, 0.0, float(orig_h))

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        keep_indices = _nms_per_class(boxes_xyxy, scores, class_ids)

        for idx, k in enumerate(keep_indices, start=1):
            bx1, by1, bx2, by2 = boxes_xyxy[k]
            cid = int(class_ids[k])
            cname = names.get(cid, str(cid))
            nx = _clamp01(bx1 / orig_w)
            ny = _clamp01(by1 / orig_h)
            nw = _clamp01((bx2 - bx1) / orig_w)
            nh = _clamp01((by2 - by1) / orig_h)
            if nw <= 0 or nh <= 0:
                continue

            detections.append(
                {
                    "id": f"{analysis_id}-det-{idx}",
                    "classId": cid,
                    "className": cname,
                    "confidence": round(float(scores[k]), 4),
                    "boundingBox": {
                        "x": round(nx, 6),
                        "y": round(ny, 6),
                        "width": round(nw, 6),
                        "height": round(nh, 6),
                    },
                }
            )

    preview_url = _encode_preview_data_url(pil_img)

    return JSONResponse(
        {
            "analysisId": analysis_id,
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "status": "completed",
            "isDemo": False,
            "persistence": "stateless",
            "source": {
                "fileName": filename,
                "mediaType": "image",
                "width": orig_w,
                "height": orig_h,
            },
            "model": {
                "name": "YOLOv8n",
                "experiment": "15-epochs",
                "runtime": "onnxruntime",
                "device": "cpu",
                "inferenceTimeMs": elapsed_ms,
            },
            "settings": {
                "confidenceThreshold": conf_threshold,
            },
            "summary": _summarize_detections(detections),
            "detections": detections,
            "media": {
                "originalUrl": preview_url,
                "annotatedUrl": preview_url,
            },
        }
    )


@app.get("/api/analyses")
def list_analyses() -> JSONResponse:
    # Stateless serverless runtime: user session history is stored locally in browser
    return JSONResponse({"analyses": [], "persistence": "stateless"})
