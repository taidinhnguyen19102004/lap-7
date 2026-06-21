from __future__ import annotations

import csv
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Query, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from vision_engines import ZooState, run_task, TASKS

# -----------------------------
# Constants
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CAPTURE_DIR = DATA_DIR / "captures"
SAMPLE_DIR = DATA_DIR / "sample_images"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models" / "pretrained"

for d in [DATA_DIR, CAPTURE_DIR, SAMPLE_DIR, OUTPUT_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI(
    title="Lab 7 Extended - Computer Vision Model Zoo for AIoT",
    description="Trải nghiệm 8 nhóm model thị giác: Detection, Tracking, Pose, Hand, Face, OCR, Segmentation, Motion.",
    version="2.0.0"
)
app.mount("/captures", StaticFiles(directory=str(CAPTURE_DIR)), name="captures")
app.mount("/sample_images", StaticFiles(directory=str(SAMPLE_DIR)), name="sample_images")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

GLOBAL_STATES: Dict[str, ZooState] = {}

# -----------------------------
# Task descriptions & parameters
# -----------------------------
TASK_DESCRIPTIONS = {
    "detection": "YOLO object detection: bbox, class, confidence.",
    "tracking_counting": "Tracking & counting: object ID, trajectory, line count.",
    "pose_landmark": "Pose landmark: body keypoints for posture analysis.",
    "hand_gesture": "Hand gesture: hand landmarks and simple gesture label.",
    "face_landmark": "Face landmark: face points for attention/drowsiness.",
    "ocr": "OCR: read text from image/camera.",
    "segmentation": "Segmentation: mask/region output instead of bbox.",
    "opencv_motion": "OpenCV motion: frame difference as non-deep-learning baseline."
}

TASK_PARAMS = {
    "detection": {
        "conf": {"type": "float", "min": 0.1, "max": 0.9, "default": 0.35, "step": 0.05, "label": "Confidence threshold"},
        "classes": {"type": "string", "default": "", "label": "Filter classes (comma-separated)"},
        "model_path": {"type": "string", "default": "yolov8n.pt", "label": "Model path"}
    },
    "tracking_counting": {
        "line_ratio": {"type": "float", "min": 0.1, "max": 0.9, "default": 0.55, "step": 0.05, "label": "Line position (ratio)"},
        "min_area": {"type": "int", "min": 200, "max": 5000, "default": 1000, "step": 100, "label": "Min contour area"}
    },
    "pose_landmark": {
        "min_conf": {"type": "float", "min": 0.1, "max": 0.9, "default": 0.5, "step": 0.05, "label": "Min detection confidence"}
    },
    "hand_gesture": {
        "min_conf": {"type": "float", "min": 0.1, "max": 0.9, "default": 0.5, "step": 0.05, "label": "Min detection confidence"}
    },
    "face_landmark": {
        "min_conf": {"type": "float", "min": 0.1, "max": 0.9, "default": 0.5, "step": 0.05, "label": "Min detection confidence"}
    },
    "ocr": {
        "text_conf": {"type": "float", "min": 0.1, "max": 0.9, "default": 0.5, "step": 0.05, "label": "Text confidence threshold"}
    },
    "segmentation": {
        "alpha": {"type": "float", "min": 0.1, "max": 0.8, "default": 0.35, "step": 0.05, "label": "Mask transparency"}
    },
    "opencv_motion": {
        "motion_threshold": {"type": "int", "min": 5, "max": 80, "default": 25, "step": 5, "label": "Motion sensitivity"},
        "min_area": {"type": "int", "min": 200, "max": 5000, "default": 800, "step": 100, "label": "Min motion area"}
    }
}

# -----------------------------
# Helpers
# -----------------------------
def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")

def append_csv(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    keys = list(row.keys())
    with path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        if not exists:
            writer.writeheader()
        writer.writerow(row)

def log_result(task: str, records: List[Dict], event: Dict, image_id: str, annotated_path: str, elapsed_ms: float, params: Optional[Dict[str, Any]] = None) -> None:
    event_id = str(uuid.uuid4())[:8]
    append_csv(OUTPUT_DIR / "model_zoo_event_log.csv", {
        "event_id": event_id,
        "timestamp": now_iso(),
        "task": task,
        "event_type": event.get("event_type", "MODEL_ZOO_RESULT"),
        "severity": event.get("severity", "NORMAL"),
        "num_records": event.get("num_records", len(records)),
        "image_id": image_id,
        "annotated_path": annotated_path,
        "elapsed_ms": round(elapsed_ms, 2),
        "params": json.dumps(params or {}),
        "explanation": event.get("explanation", ""),
        "action_hint": event.get("action_hint", ""),
    })
    log_map = {
        "detection": "detection_log.csv",
        "tracking_counting": "tracking_count_log.csv",
        "pose_landmark": "pose_log.csv",
        "hand_gesture": "gesture_log.csv",
        "face_landmark": "face_log.csv",
        "ocr": "ocr_log.csv",
        "segmentation": "segmentation_log.csv",
        "opencv_motion": "motion_log.csv",
    }
    for r in records:
        row = {
            "record_id": str(uuid.uuid4())[:8],
            "timestamp": now_iso(),
            "task": task,
            "image_id": image_id,
            "annotated_path": annotated_path,
            "elapsed_ms": round(elapsed_ms, 2),
            "params": json.dumps(params or {}),
            "record_json": json.dumps(r, ensure_ascii=False),
        }
        append_csv(OUTPUT_DIR / log_map.get(task, "task_log.csv"), row)

def open_capture(source: str):
    try:
        if str(source).isdigit():
            cap = cv2.VideoCapture(int(source))
        else:
            cap = cv2.VideoCapture(source)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap
    except Exception:
        pass
    return None

def synthetic_frame(counter: int = 0) -> np.ndarray:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = (32, 37, 45)
    cv2.putText(img, "LAB 7 MODEL ZOO", (150, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (230,230,230), 2)
    x = 80 + (counter * 9) % 420
    cv2.rectangle(img, (x, 160), (x+120, 300), (60, 160, 255), -1)
    cv2.circle(img, (420, 260), 60, (80, 220, 120), -1)
    cv2.putText(img, "AIOT LAB 7", (210, 410), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2)
    return img

def encode_jpg(frame: np.ndarray, quality: int = 75) -> bytes:
    ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Could not encode frame")
    return buf.tobytes()

def extract_task_params(task: str, query_params: Dict[str, Any]) -> Dict[str, Any]:
    """Lấy các tham số hợp lệ cho task từ query dict."""
    params = {}
    task_spec = TASK_PARAMS.get(task, {})
    for key, spec in task_spec.items():
        if key in query_params:
            val = query_params[key]
            if spec["type"] == "float":
                try:
                    val = float(val)
                except:
                    val = spec["default"]
            elif spec["type"] == "int":
                try:
                    val = int(float(val))
                except:
                    val = spec["default"]
            # String thì giữ nguyên
            params[key] = val
        else:
            params[key] = spec["default"]
    return params

# -----------------------------
# Routes
# -----------------------------
@app.get("/", response_class=HTMLResponse)
def home():
    return (BASE_DIR / "index.html").read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {"status": "ok", "service": "lab7_cv_model_zoo", "time": now_iso()}

@app.get("/tasks")
def get_tasks():
    return {"tasks": TASK_DESCRIPTIONS}

@app.get("/task-params")
def get_task_params(task: str = Query("detection")):
    """Trả về danh sách tham số và giá trị mặc định cho task."""
    if task not in TASK_PARAMS:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"task": task, "params": TASK_PARAMS[task]}

@app.get("/video_feed")
def video_feed(
    task: str = Query("detection"),
    source: str = Query("0"),
    detect_every: int = Query(3),
    session_id: str = Query("default"),
    **kwargs
):
    state_key = session_id + '_' + task
    if state_key not in GLOBAL_STATES:
        GLOBAL_STATES[state_key] = ZooState()
    state = GLOBAL_STATES[state_key]

    # Lọc tham số theo task
    params = extract_task_params(task, kwargs)

    def gen():
        cap = open_capture(source)
        counter = 0
        last_annotated = None
        try:
            while True:
                if cap is None:
                    frame = synthetic_frame(counter)
                else:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        frame = synthetic_frame(counter)
                start = time.perf_counter()
                if counter % max(1, detect_every) == 0 or last_annotated is None:
                    annotated, records, event = run_task(task, frame, state=state, **params)
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    if counter % 15 == 0:
                        image_id = f"stream_{session_id}_{counter}"
                        log_result(task, records, event, image_id, "stream", elapsed_ms, params)
                    last_annotated = annotated
                else:
                    annotated = last_annotated
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encode_jpg(annotated, 72) + b"\r\n"
                counter += 1
                time.sleep(0.04)
        finally:
            if cap is not None:
                cap.release()

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/run_task")
async def run_task_upload(
    file: UploadFile = File(...),
    task: str = Query("detection"),
    **kwargs
):
    raw = await file.read()
    arr = np.frombuffer(raw, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"error": "Could not decode image"}, status_code=400)

    params = extract_task_params(task, kwargs)
    image_id = str(uuid.uuid4())[:8]
    raw_path = CAPTURE_DIR / f"{image_id}_raw.jpg"
    annotated_path = CAPTURE_DIR / f"{image_id}_{task}.jpg"
    cv2.imwrite(str(raw_path), frame)

    state_key = "upload_" + task
    if state_key not in GLOBAL_STATES:
        GLOBAL_STATES[state_key] = ZooState()
    state = GLOBAL_STATES[state_key]

    start = time.perf_counter()
    annotated, records, event = run_task(task, frame, state=state, **params)
    elapsed_ms = (time.perf_counter() - start) * 1000
    cv2.imwrite(str(annotated_path), annotated)
    log_result(task, records, event, image_id, str(annotated_path.relative_to(BASE_DIR)), elapsed_ms, params)

    return {
        "image_id": image_id,
        "task": task,
        "params": params,
        "raw_image_url": f"/captures/{raw_path.name}",
        "annotated_image_url": f"/captures/{annotated_path.name}",
        "elapsed_ms": round(elapsed_ms, 2),
        "records": records,
        "event": event,
    }

@app.get("/run_sample")
def run_sample(
    task: str = Query("detection"),
    **kwargs
):
    frame = synthetic_frame(3)
    params = extract_task_params(task, kwargs)
    image_id = str(uuid.uuid4())[:8]
    annotated_path = CAPTURE_DIR / f"sample_{image_id}_{task}.jpg"

    state_key = "sample_" + task
    if state_key not in GLOBAL_STATES:
        GLOBAL_STATES[state_key] = ZooState()
    state = GLOBAL_STATES[state_key]

    start = time.perf_counter()
    annotated, records, event = run_task(task, frame, state=state, **params)
    elapsed_ms = (time.perf_counter() - start) * 1000
    cv2.imwrite(str(annotated_path), annotated)
    log_result(task, records, event, image_id, str(annotated_path.relative_to(BASE_DIR)), elapsed_ms, params)

    return {
        "task": task,
        "params": params,
        "annotated_image_url": f"/captures/{annotated_path.name}",
        "elapsed_ms": round(elapsed_ms, 2),
        "records": records,
        "event": event,
    }

@app.get("/logs/{name}")
def get_log(name: str):
    safe = ''.join(ch for ch in name if ch.isalnum() or ch in ['_', '-', '.'])
    path = OUTPUT_DIR / safe
    if not path.exists():
        return {"rows": [], "message": f"{safe} does not exist yet"}
    with path.open('r', encoding='utf-8') as f:
        return {"name": safe, "content": f.read()[-12000:]}

@app.get("/state")
def get_state(session_id: str = "default", task: str = "detection"):
    """Lấy trạng thái tracking/motion để debug."""
    key = session_id + '_' + task
    if key in GLOBAL_STATES:
        state = GLOBAL_STATES[key]
        return {
            "count_in": state.count_in,
            "count_out": state.count_out,
            "tracking_next_id": state.tracking_next_id,
            "num_tracked": len(state.tracking_objects),
            "motion_history": state.motion_history[-10:] if hasattr(state, 'motion_history') else []
        }
    return {"error": "State not found"}

@app.post("/reset_state")
def reset_state(session_id: str = "default", task: str = "detection"):
    key = session_id + '_' + task
    GLOBAL_STATES[key] = ZooState()
    return {"status": "reset", "key": key}