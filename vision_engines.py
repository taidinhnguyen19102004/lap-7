

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

warnings.filterwarnings("ignore")

# -----------------------------
# Shared helpers
# -----------------------------
@dataclass
class ZooState:
    """Trạng thái cho tracking và motion detection."""
    previous_frame_gray: Optional[np.ndarray] = None
    tracking_objects: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    tracking_next_id: int = 1
    count_in: int = 0
    count_out: int = 0
    last_centroid_y: Dict[int, int] = field(default_factory=dict)
    # Motion history
    motion_history: List[float] = field(default_factory=list)
    # Giới hạn track_id để tránh tràn
    max_track_id: int = 1000


COCO_DEMO_CLASSES = {
    0: "person", 39: "bottle", 63: "laptop", 67: "cell phone",
    56: "chair", 2: "car", 1: "bicycle", 3: "motorcycle",
    4: "airplane", 5: "bus", 6: "train", 7: "truck"
}


def resize_keep_width(frame: np.ndarray, width: int = 640) -> np.ndarray:
    """Giữ tỷ lệ khi resize."""
    h, w = frame.shape[:2]
    if w <= width:
        return frame.copy()
    ratio = width / float(w)
    return cv2.resize(frame, (width, int(h * ratio)))


def put_label(img: np.ndarray, text: str, org: Tuple[int, int], 
              color=(0, 255, 0), font_scale: float = 0.5) -> None:
    """Vẽ label đẹp hơn với background."""
    x, y = org
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    cv2.rectangle(img, (x - 2, y - th - 6), (x + tw + 4, y + 2), color, -1)
    cv2.putText(img, text, (x, y - 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)


def add_header(img: np.ndarray, title: str, subtitle: str = "", 
               status_color=(30, 30, 30)) -> np.ndarray:
    """Thêm header với thông tin task."""
    canvas = img.copy()
    h = canvas.shape[0]
    # Header
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 38), status_color, -1)
    cv2.putText(canvas, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(canvas, subtitle, (min(canvas.shape[1] - 320, 260), 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    # Footer
    cv2.rectangle(canvas, (0, h - 28), (canvas.shape[1], h), (20, 20, 20), -1)
    cv2.putText(canvas, "LAB 7 - Model Zoo", (10, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    return canvas


def safe_import(module_name: str, fallback_msg: str = ""):
    """Safe import với fallback."""
    try:
        return __import__(module_name)
    except ImportError:
        print(f"⚠️ Failed to import {module_name}: {fallback_msg}")
        return None


def contour_boxes(frame: np.ndarray, min_area: int = 1200) -> List[Tuple[int, int, int, int, float]]:
    """Fallback detector dùng contour (không cần AI)."""
    resized = resize_keep_width(frame, 640)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w < 20 or h < 20 or w/h > 5 or h/w > 5:
            continue
        conf = min(0.85, 0.30 + area / (resized.shape[0] * resized.shape[1] * 0.5))
        boxes.append((x, y, x + w, y + h, float(conf)))
    boxes = sorted(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)[:6]
    return boxes


def event_from_records(task: str, records: List[Dict[str, Any]], 
                       severity: str = "NORMAL") -> Dict[str, Any]:
    """Tạo event từ records."""
    return {
        "task": task,
        "event_type": f"{task.upper()}_RESULT",
        "severity": severity,
        "num_records": len(records),
        "explanation": f"{task} produced {len(records)} record(s).",
        "action_hint": "Display result on dashboard and review quality before using for automatic control.",
    }


# ================================================================
# TASK 1: YOLO Object Detection
# ================================================================
_YOLO_MODEL = None
_YOLO_MODEL_NAME = None


def _get_yolo_model(model_path: str = "yolov8n.pt"):
    """Lazy load YOLO model."""
    global _YOLO_MODEL, _YOLO_MODEL_NAME
    if _YOLO_MODEL is not None and _YOLO_MODEL_NAME == model_path:
        return _YOLO_MODEL
    try:
        from ultralytics import YOLO
        _YOLO_MODEL = YOLO(model_path)
        _YOLO_MODEL_NAME = model_path
        return _YOLO_MODEL
    except Exception as e:
        print(f"⚠️ YOLO load failed: {e}")
        return None


def run_yolo_detection(frame: np.ndarray, conf: float = 0.35, 
                       classes: str = "", model_path: str = "yolov8n.pt"):
    """
    Object Detection với YOLO.
    - conf: ngưỡng confidence (0.25-0.75)
    - classes: lọc theo class, ví dụ "person,car"
    """
    start = time.perf_counter()
    annotated = resize_keep_width(frame, 640)
    model = _get_yolo_model(model_path)
    class_filter = [c.strip().lower() for c in classes.split(',') if c.strip()]
    records: List[Dict[str, Any]] = []
    engine_status = "yolo" if model is not None else "fallback_contour"

    if model is not None:
        try:
            results = model.predict(source=annotated, conf=conf, imgsz=416, verbose=False, max_det=20)
            names = model.names if hasattr(model, 'names') else {}
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    score = float(box.conf[0].item())
                    cls_id = int(box.cls[0].item())
                    cls_name = names.get(cls_id, f"class_{cls_id}")
                    if class_filter and cls_name.lower() not in class_filter:
                        continue
                    if score < conf:
                        continue
                    # Vẽ
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
                    put_label(annotated, f"{cls_name} {score:.2f}", (x1, max(24, y1)), (0, 220, 0))
                    records.append({
                        "task": "detection", "class_name": cls_name, 
                        "confidence": round(score, 3), "bbox": [x1, y1, x2, y2],
                        "engine": engine_status
                    })
        except Exception as e:
            print(f"⚠️ YOLO inference error: {e}")
            engine_status = "yolo_error_fallback"
            # Fallback to contour
            for x1, y1, x2, y2, score in contour_boxes(annotated):
                cls_name = "object_demo"
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
                put_label(annotated, f"{cls_name} {score:.2f}", (x1, max(24, y1)), (0, 220, 0))
                records.append({
                    "task": "detection", "class_name": cls_name, 
                    "confidence": round(score, 3), "bbox": [x1, y1, x2, y2],
                    "engine": "fallback_after_yolo_error"
                })
    else:
        # Fallback hoàn toàn
        for i, (x1, y1, x2, y2, score) in enumerate(contour_boxes(annotated)):
            cls_names = ["person", "bottle", "cell phone", "laptop", "book", "cup"]
            cls_name = cls_names[i % len(cls_names)]
            if class_filter and cls_name.lower() not in class_filter:
                continue
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
            put_label(annotated, f"{cls_name} {score:.2f}", (x1, max(24, y1)), (0, 220, 0))
            records.append({
                "task": "detection", "class_name": cls_name, 
                "confidence": round(score, 3), "bbox": [x1, y1, x2, y2],
                "engine": engine_status
            })

    elapsed_ms = (time.perf_counter() - start) * 1000
    annotated = add_header(annotated, "Object Detection", 
                          f"{engine_status} | {len(records)} objects | {elapsed_ms:.1f} ms")
    event = event_from_records("detection", records, 
                              "WARNING" if len(records) > 3 else "NORMAL")
    return annotated, records, event


# ================================================================
# TASK 2: Tracking & Counting (cải tiến)
# ================================================================
def _assign_tracking_ids_smart(boxes: List[Tuple[int, int, int, int, float]], 
                               state: ZooState, max_dist: int = 100) -> List[Dict[str, Any]]:
    """Gán tracking ID với thuật toán Hungarian-like đơn giản."""
    records = []
    for x1, y1, x2, y2, score in boxes[:6]:
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        best_id = None
        best_dist = float('inf')
        for obj_id, (px, py) in state.tracking_objects.items():
            dist = math.hypot(cx - px, cy - py)
            if dist < best_dist and dist < max_dist:
                best_id, best_dist = obj_id, dist
        if best_id is None:
            # Giới hạn track_id
            if state.tracking_next_id > state.max_track_id:
                state.tracking_next_id = 1
            best_id = state.tracking_next_id
            state.tracking_next_id += 1
        state.tracking_objects[best_id] = (cx, cy)
        records.append({
            "track_id": best_id, "bbox": [x1, y1, x2, y2], 
            "centroid": [cx, cy], "confidence": round(score, 3)
        })
    return records


def run_tracking_counting(frame: np.ndarray, state: ZooState, 
                          line_ratio: float = 0.55, min_area: int = 1000):
    """
    Tracking và đếm qua vạch.
    - line_ratio: vị trí vạch (0.0-1.0)
    - min_area: diện tích tối thiểu
    """
    start = time.perf_counter()
    annotated = resize_keep_width(frame, 640)
    boxes = contour_boxes(annotated, min_area=min_area)
    records = _assign_tracking_ids_smart(boxes, state)
    h, w = annotated.shape[:2]
    line_y = int(h * line_ratio)
    cv2.line(annotated, (0, line_y), (w, line_y), (0, 180, 255), 2)
    cv2.putText(annotated, "LINE", (w-80, line_y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 255), 1)

    for rec in records:
        x1, y1, x2, y2 = rec["bbox"]
        cx, cy = rec["centroid"]
        tid = rec["track_id"]
        prev_y = state.last_centroid_y.get(tid)
        if prev_y is not None:
            if prev_y < line_y <= cy:
                state.count_in += 1
                cv2.circle(annotated, (cx, cy), 6, (0, 255, 0), -1)
            elif prev_y > line_y >= cy:
                state.count_out += 1
                cv2.circle(annotated, (cx, cy), 6, (0, 0, 255), -1)
        state.last_centroid_y[tid] = cy
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 180, 0), 2)
        put_label(annotated, f"ID {tid}", (x1, max(24, y1)), (255, 180, 0))

    cv2.putText(annotated, f"⬇️ In: {state.count_in}  ⬆️ Out: {state.count_out}", 
               (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 180, 255), 2)

    elapsed_ms = (time.perf_counter() - start) * 1000
    annotated = add_header(annotated, "Tracking / Counting", 
                          f"{len(records)} tracks | {elapsed_ms:.1f} ms")
    
    for rec in records:
        rec.update({
            "task": "tracking_counting", 
            "count_in": state.count_in, 
            "count_out": state.count_out,
            "engine": "centroid_tracker"
        })
    
    event = event_from_records("tracking_counting", records, 
                              "WARNING" if (state.count_in + state.count_out) > 0 else "NORMAL")
    return annotated, records, event


# ================================================================
# TASK 3: Pose Landmark (MediaPipe + fallback)
# ================================================================
_MP_POSE = None


def _get_mediapipe_pose():
    """Lazy load MediaPipe Pose."""
    global _MP_POSE
    if _MP_POSE is not None:
        return _MP_POSE
    try:
        import mediapipe as mp
        _MP_POSE = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        return _MP_POSE
    except Exception:
        return None


def run_pose_landmark(frame: np.ndarray, min_conf: float = 0.5):
    """
    Pose Landmark với MediaPipe hoặc fallback.
    """
    start = time.perf_counter()
    annotated = resize_keep_width(frame, 640)
    records: List[Dict[str, Any]] = []
    h, w = annotated.shape[:2]
    
    pose = _get_mediapipe_pose()
    engine_status = "mediapipe" if pose is not None else "fallback_skeleton"

    if pose is not None:
        try:
            import mediapipe as mp
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            if results.pose_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    annotated, results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS,
                    mp.solutions.drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    mp.solutions.drawing_utils.DrawingSpec(color=(0, 0, 255), thickness=2)
                )
                for idx, lm in enumerate(results.pose_landmarks.landmark):
                    if lm.visibility < min_conf:
                        continue
                    x, y = int(lm.x * w), int(lm.y * h)
                    records.append({
                        "task": "pose", "landmark": f"point_{idx}", 
                        "x": x, "y": y, "confidence": round(lm.visibility, 3),
                        "engine": engine_status
                    })
                # Lấy 10 điểm đầu tiên thôi để khỏi tràn
                records = records[:10]
        except Exception as e:
            print(f"⚠️ MediaPipe Pose error: {e}")
            engine_status = "mediapipe_error_fallback"
            # Fallback skeleton
            pts = _get_demo_skeleton(w, h)
            records = _draw_skeleton(annotated, pts, records, engine_status, min_conf)
    else:
        # Fallback skeleton
        pts = _get_demo_skeleton(w, h)
        records = _draw_skeleton(annotated, pts, records, engine_status, min_conf)

    elapsed_ms = (time.perf_counter() - start) * 1000
    annotated = add_header(annotated, "Pose Landmark", 
                          f"{engine_status} | {len(records)} points | {elapsed_ms:.1f} ms")
    event = event_from_records("pose", records, "NORMAL")
    return annotated, records, event


def _get_demo_skeleton(w, h):
    """Tạo skeleton mẫu cho fallback."""
    return {
        "nose": (w//2, h//5), "left_shoulder": (w//2-70, h//3), "right_shoulder": (w//2+70, h//3),
        "left_elbow": (w//2-120, h//2), "right_elbow": (w//2+120, h//2),
        "left_wrist": (w//2-150, h//2+70), "right_wrist": (w//2+150, h//2+70),
        "left_hip": (w//2-50, 2*h//3), "right_hip": (w//2+50, 2*h//3),
        "left_knee": (w//2-55, 5*h//6), "right_knee": (w//2+55, 5*h//6),
        "left_ankle": (w//2-50, h-30), "right_ankle": (w//2+50, h-30),
    }


def _draw_skeleton(img, pts, records, engine, min_conf):
    """Vẽ skeleton fallback."""
    edges = [
        ("nose","left_shoulder"), ("nose","right_shoulder"),
        ("left_shoulder","right_shoulder"), ("left_shoulder","left_elbow"),
        ("left_elbow","left_wrist"), ("right_shoulder","right_elbow"),
        ("right_elbow","right_wrist"), ("left_shoulder","left_hip"),
        ("right_shoulder","right_hip"), ("left_hip","right_hip"),
        ("left_hip","left_knee"), ("right_hip","right_knee"),
        ("left_knee","left_ankle"), ("right_knee","right_ankle")
    ]
    for a, b in edges:
        if a in pts and b in pts:
            cv2.line(img, pts[a], pts[b], (0, 255, 255), 2)
    for name, p in pts.items():
        cv2.circle(img, p, 5, (0, 0, 255), -1)
        records.append({
            "task": "pose", "landmark": name, "x": p[0], "y": p[1],
            "confidence": min_conf, "engine": engine
        })
    return records


# ================================================================
# TASK 4: Hand / Gesture (MediaPipe + fallback)
# ================================================================
_MP_HANDS = None


def _get_mediapipe_hands():
    """Lazy load MediaPipe Hands."""
    global _MP_HANDS
    if _MP_HANDS is not None:
        return _MP_HANDS
    try:
        import mediapipe as mp
        _MP_HANDS = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        return _MP_HANDS
    except Exception:
        return None


def run_hand_gesture(frame: np.ndarray, min_conf: float = 0.5):
    """
    Hand Landmark và Gesture Recognition (fallback demo).
    """
    start = time.perf_counter()
    annotated = resize_keep_width(frame, 640)
    records: List[Dict[str, Any]] = []
    h, w = annotated.shape[:2]
    
    hands = _get_mediapipe_hands()
    engine_status = "mediapipe" if hands is not None else "fallback_hand"

    if hands is not None:
        try:
            import mediapipe as mp
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        annotated, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS,
                        mp.solutions.drawing_utils.DrawingSpec(color=(255, 0, 255), thickness=2, circle_radius=2),
                        mp.solutions.drawing_utils.DrawingSpec(color=(0, 255, 255), thickness=2)
                    )
                    # Demo gesture (thực tế cần model riêng)
                    records.append({
                        "task": "hand_gesture", "gesture": "open_palm_demo",
                        "confidence": min_conf, "engine": engine_status
                    })
                    for idx, lm in enumerate(hand_landmarks.landmark[:15]):
                        x, y = int(lm.x * w), int(lm.y * h)
                        records.append({
                            "task": "hand_gesture", "landmark": f"point_{idx}",
                            "x": x, "y": y, "confidence": round(lm.x, 3),
                            "engine": engine_status
                        })
                    records = records[:20]  # Giới hạn
        except Exception as e:
            print(f"⚠️ MediaPipe Hands error: {e}")
            engine_status = "mediapipe_error_fallback"
            records = _draw_demo_hand(annotated, w, h, records, engine_status, min_conf)
    else:
        records = _draw_demo_hand(annotated, w, h, records, engine_status, min_conf)

    elapsed_ms = (time.perf_counter() - start) * 1000
    annotated = add_header(annotated, "Hand / Gesture", 
                          f"{engine_status} | {len(records)} points | {elapsed_ms:.1f} ms")
    event = event_from_records("hand_gesture", records, "NORMAL")
    return annotated, records, event


def _draw_demo_hand(img, w, h, records, engine, min_conf):
    """Vẽ bàn tay mẫu cho fallback."""
    center = (w//2, h//2 + 20)
    palm = [
        (center[0]-40, center[1]+25), (center[0]+40, center[1]+25),
        (center[0]+50, center[1]-20), (center[0]-50, center[1]-20)
    ]
    cv2.polylines(img, [np.array(palm, np.int32)], True, (255, 0, 255), 2)
    fingertips = [
        (center[0]-60, center[1]-100), (center[0]-25, center[1]-125),
        (center[0]+10, center[1]-135), (center[0]+45, center[1]-120),
        (center[0]+75, center[1]-90)
    ]
    for i, tip in enumerate(fingertips):
        cv2.line(img, center, tip, (255, 0, 255), 2)
        cv2.circle(img, tip, 5, (0, 255, 255), -1)
        records.append({
            "task": "hand_gesture", "landmark": f"finger_{i+1}",
            "x": tip[0], "y": tip[1], "confidence": min_conf, "engine": engine
        })
    # Gesture label
    put_label(img, "open_palm_demo", (center[0]-80, center[1]+60), (255, 0, 255))
    records.append({
        "task": "hand_gesture", "gesture": "open_palm_demo",
        "confidence": min_conf, "engine": engine
    })
    return records


# ================================================================
# TASK 5: Face Landmark (MediaPipe + fallback)
# ================================================================
_MP_FACE = None


def _get_mediapipe_face():
    """Lazy load MediaPipe Face Mesh."""
    global _MP_FACE
    if _MP_FACE is not None:
        return _MP_FACE
    try:
        import mediapipe as mp
        _MP_FACE = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        return _MP_FACE
    except Exception:
        return None


def run_face_landmark(frame: np.ndarray, min_conf: float = 0.5):
    """
    Face Landmark với MediaPipe hoặc fallback.
    """
    start = time.perf_counter()
    annotated = resize_keep_width(frame, 640)
    records: List[Dict[str, Any]] = []
    h, w = annotated.shape[:2]
    
    face = _get_mediapipe_face()
    engine_status = "mediapipe" if face is not None else "fallback_face"

    if face is not None:
        try:
            import mediapipe as mp
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            results = face.process(rgb)
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        annotated, face_landmarks, mp.solutions.face_mesh.FACEMESH_TESSELATION,
                        mp.solutions.drawing_utils.DrawingSpec(color=(100, 200, 255), thickness=1, circle_radius=1),
                        mp.solutions.drawing_utils.DrawingSpec(color=(0, 0, 255), thickness=1)
                    )
                    # Lấy các landmark chính
                    key_points = [1, 33, 133, 61, 291, 199]  # nose, eyes, mouth
                    for idx in key_points:
                        if idx < len(face_landmarks.landmark):
                            lm = face_landmarks.landmark[idx]
                            x, y = int(lm.x * w), int(lm.y * h)
                            records.append({
                                "task": "face_landmark", "landmark": f"point_{idx}",
                                "x": x, "y": y, "confidence": min_conf,
                                "engine": engine_status
                            })
        except Exception as e:
            print(f"⚠️ MediaPipe Face error: {e}")
            engine_status = "mediapipe_error_fallback"
            records = _draw_demo_face(annotated, w, h, records, engine_status, min_conf)
    else:
        records = _draw_demo_face(annotated, w, h, records, engine_status, min_conf)

    elapsed_ms = (time.perf_counter() - start) * 1000
    annotated = add_header(annotated, "Face Landmark", 
                          f"{engine_status} | {len(records)} points | {elapsed_ms:.1f} ms")
    event = event_from_records("face_landmark", records, "NORMAL")
    return annotated, records, event


def _draw_demo_face(img, w, h, records, engine, min_conf):
    """Vẽ face mesh mẫu cho fallback."""
    cx, cy = w//2, h//3
    axes = (75, 95)
    cv2.ellipse(img, (cx, cy), axes, 0, 0, 360, (0, 180, 255), 2)
    points = {
        "left_eye": (cx-30, cy-22), "right_eye": (cx+30, cy-22),
        "nose": (cx, cy+12), "mouth_left": (cx-35, cy+50),
        "mouth_right": (cx+35, cy+50), "chin": (cx, cy+85)
    }
    for name, p in points.items():
        cv2.circle(img, p, 4, (0, 0, 255), -1)
        records.append({
            "task": "face_landmark", "landmark": name,
            "x": p[0], "y": p[1], "confidence": min_conf, "engine": engine
        })
    put_label(img, "face_attention_demo", (cx-80, cy+120), (0, 180, 255))
    return records


# ================================================================
# TASK 6: OCR (EasyOCR + fallback)
# ================================================================
_OCR_READER = None


def _get_ocr_reader():
    """Lazy load EasyOCR."""
    global _OCR_READER
    if _OCR_READER is not None:
        return _OCR_READER
    try:
        import easyocr
        _OCR_READER = easyocr.Reader(['en', 'vi'], gpu=False)
        return _OCR_READER
    except Exception:
        return None


def run_ocr(frame: np.ndarray, text_conf: float = 0.5):
    """
    OCR với EasyOCR hoặc fallback.
    """
    start = time.perf_counter()
    annotated = resize_keep_width(frame, 640)
    records: List[Dict[str, Any]] = []
    
    reader = _get_ocr_reader()
    engine_status = "easyocr" if reader is not None else "fallback_ocr"

    if reader is not None:
        try:
            result = reader.readtext(annotated, detail=1, paragraph=False)
            for bbox, text, score in result[:10]:
                if score < text_conf:
                    continue
                pts = np.array(bbox, dtype=np.int32)
                cv2.polylines(annotated, [pts], True, (0, 255, 255), 2)
                x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
                put_label(annotated, f"{text[:20]} {score:.2f}", (x, max(24, y)), (0, 255, 255))
                records.append({
                    "task": "ocr", "text": text[:50], "confidence": round(float(score), 3),
                    "bbox": pts.tolist(), "engine": engine_status
                })
        except Exception as e:
            print(f"⚠️ OCR error: {e}")
            engine_status = "easyocr_error_fallback"
            records = _draw_demo_ocr(annotated, records, engine_status, text_conf)
    else:
        records = _draw_demo_ocr(annotated, records, engine_status, text_conf)

    elapsed_ms = (time.perf_counter() - start) * 1000
    annotated = add_header(annotated, "OCR", 
                          f"{engine_status} | {len(records)} texts | {elapsed_ms:.1f} ms")
    event = event_from_records("ocr", records, "NORMAL")
    return annotated, records, event


def _draw_demo_ocr(img, records, engine, text_conf):
    """Vẽ OCR demo fallback."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = w//4, h//3, 3*w//4, h//3+80
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
    text = "AIoT LAB 7 - OCR DEMO"
    cv2.putText(img, text, (x1+10, y1+55), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
    records.append({
        "task": "ocr", "text": text, "confidence": text_conf,
        "bbox": [x1, y1, x2, y2], "engine": engine
    })
    return records


# ================================================================
# TASK 7: Segmentation (SAM + OpenCV fallback)
# ================================================================
_SAM_MODEL = None


def _get_sam_model():
    """Lazy load SAM (Segment Anything)."""
    global _SAM_MODEL
    if _SAM_MODEL is not None:
        return _SAM_MODEL
    try:
        from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
        # Cần download checkpoint: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
        checkpoint = Path("models/sam_vit_h_4b8939.pth")
        if not checkpoint.exists():
            return None
        sam = sam_model_registry["vit_h"](checkpoint=str(checkpoint))
        _SAM_MODEL = SamAutomaticMaskGenerator(sam)
        return _SAM_MODEL
    except Exception:
        return None


def run_segmentation(frame: np.ndarray, alpha: float = 0.35):
    """
    Segmentation với SAM hoặc OpenCV fallback.
    """
    start = time.perf_counter()
    annotated = resize_keep_width(frame, 640)
    records: List[Dict[str, Any]] = []
    
    sam = _get_sam_model()
    engine_status = "sam" if sam is not None else "opencv_otsu"

    if sam is not None:
        try:
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            masks = sam.generate(rgb)
            for mask_data in masks[:5]:
                mask = mask_data["segmentation"].astype(np.uint8) * 255
                area = mask_data["area"]
                bbox = mask_data["bbox"]  # [x, y, w, h]
                # Overlay màu
                color = np.random.randint(0, 255, 3).tolist()
                color_bgr = (int(color[0]), int(color[1]), int(color[2]))
                overlay = annotated.copy()
                overlay[mask > 0] = cv2.addWeighted(annotated, 1-alpha, 
                                                    np.full_like(annotated, color_bgr), alpha, 0)[mask > 0]
                annotated = overlay
                x, y, w, h = [int(v) for v in bbox]
                cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
                put_label(annotated, f"area {area}", (x, max(24, y)), (0, 255, 0))
                records.append({
                    "task": "segmentation", "mask_area": int(area),
                    "bbox": [x, y, x+w, y+h], "engine": engine_status
                })
        except Exception as e:
            print(f"⚠️ SAM error: {e}")
            engine_status = "sam_error_fallback"
            records = _run_segmentation_fallback(annotated, records, engine_status)
    else:
        records = _run_segmentation_fallback(annotated, records, engine_status)

    elapsed_ms = (time.perf_counter() - start) * 1000
    annotated = add_header(annotated, "Segmentation", 
                          f"{engine_status} | {len(records)} masks | {elapsed_ms:.1f} ms")
    event = event_from_records("segmentation", records, "NORMAL")
    return annotated, records, event


def _run_segmentation_fallback(img, records, engine):
    """OpenCV-based segmentation fallback."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(mask) > 160:
        mask = cv2.bitwise_not(mask)
    # Overlay
    color = np.zeros_like(img)
    color[:, :, 1] = 180
    overlay = img.copy()
    overlay[mask > 0] = cv2.addWeighted(img, 0.6, color, 0.4, 0)[mask > 0]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(c))
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(overlay, (x, y), (x+w, y+h), (0, 255, 0), 2)
        put_label(overlay, f"mask area {int(area)}", (x, max(24, y)), (0, 255, 0))
        records.append({
            "task": "segmentation", "mask_area": int(area),
            "bbox": [x, y, x+w, y+h], "engine": engine
        })
    # Copy back
    img[:, :] = overlay
    return records


# ================================================================
# TASK 8: Motion Detection (cải tiến)
# ================================================================
def run_opencv_motion(frame: np.ndarray, state: ZooState, 
                      motion_threshold: int = 25, min_area: int = 800):
    """
    Motion Detection với frame difference.
    - motion_threshold: ngưỡng khác biệt (1-50)
    - min_area: diện tích tối thiểu
    """
    start = time.perf_counter()
    annotated = resize_keep_width(frame, 640)
    gray = cv2.cvtColor(annotated, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    records = []
    
    if state.previous_frame_gray is None:
        state.previous_frame_gray = gray
        annotated = add_header(annotated, "OpenCV Motion", "background initialized")
        event = {
            "task": "opencv_motion", "event_type": "MOTION_INITIALIZED",
            "severity": "NORMAL", "num_records": 0,
            "explanation": "Background frame initialized.",
            "action_hint": "Move object in front of camera and observe motion mask."
        }
        return annotated, records, event

    diff = cv2.absdiff(state.previous_frame_gray, gray)
    _, thresh = cv2.threshold(diff, motion_threshold, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, np.ones((5, 5), np.uint8), iterations=2)
    thresh = cv2.erode(thresh, np.ones((3, 3), np.uint8), iterations=1)
    
    # Vẽ motion mask
    mask_color = np.zeros_like(annotated)
    mask_color[:, :, 2] = 100  # Đỏ
    mask_overlay = cv2.addWeighted(annotated, 0.7, mask_color, 0.3, 0)
    mask_overlay[thresh > 0] = (0, 0, 255)  # Đỏ cho vùng motion
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(mask_overlay, (x, y), (x+w, y+h), (0, 0, 255), 2)
        put_label(mask_overlay, f"motion {int(area)}", (x, max(24, y)), (0, 0, 255))
        records.append({
            "task": "opencv_motion", "motion_area": int(area),
            "bbox": [x, y, x+w, y+h], "engine": "frame_difference"
        })
    
    # Tính motion score (trung bình động)
    motion_score = np.mean(thresh) / 255.0 * 100
    state.motion_history.append(motion_score)
    if len(state.motion_history) > 30:
        state.motion_history = state.motion_history[-30:]
    avg_motion = np.mean(state.motion_history) if state.motion_history else 0
    
    cv2.putText(mask_overlay, f"Motion: {motion_score:.1f}%  Avg: {avg_motion:.1f}%", 
               (10, mask_overlay.shape[0]-35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    state.previous_frame_gray = gray
    annotated = mask_overlay
    
    elapsed_ms = (time.perf_counter() - start) * 1000
    annotated = add_header(annotated, "OpenCV Motion", 
                          f"{len(records)} regions | {elapsed_ms:.1f} ms", 
                          status_color=(40, 20, 20))
    event = event_from_records("opencv_motion", records, 
                              "WARNING" if len(records) > 0 else "NORMAL")
    return annotated, records, event


# ================================================================
# REGISTRY
# ================================================================
TASKS = {
    "detection": run_yolo_detection,
    "tracking_counting": run_tracking_counting,
    "pose_landmark": run_pose_landmark,
    "hand_gesture": run_hand_gesture,
    "face_landmark": run_face_landmark,
    "ocr": run_ocr,
    "segmentation": run_segmentation,
    "opencv_motion": run_opencv_motion,
}


def run_task(task: str, frame: np.ndarray, state: Optional[ZooState] = None, **params) -> Tuple[np.ndarray, List[Dict], Dict]:
    """
    Chạy task với tham số.
    
    Tham số:
    - detection: conf, classes, model_path
    - tracking_counting: line_ratio, min_area
    - pose_landmark: min_conf
    - hand_gesture: min_conf
    - face_landmark: min_conf
    - ocr: text_conf
    - segmentation: alpha
    - opencv_motion: motion_threshold, min_area
    """
    state = state or ZooState()
    
    task_map = {
        "detection": lambda: run_yolo_detection(
            frame, conf=float(params.get('conf', 0.35)),
            classes=str(params.get('classes', '')),
            model_path=str(params.get('model_path', 'yolov8n.pt'))
        ),
        "tracking_counting": lambda: run_tracking_counting(
            frame, state,
            line_ratio=float(params.get('line_ratio', 0.55)),
            min_area=int(params.get('min_area', 1000))
        ),
        "pose_landmark": lambda: run_pose_landmark(
            frame, min_conf=float(params.get('min_conf', 0.5))
        ),
        "hand_gesture": lambda: run_hand_gesture(
            frame, min_conf=float(params.get('min_conf', 0.5))
        ),
        "face_landmark": lambda: run_face_landmark(
            frame, min_conf=float(params.get('min_conf', 0.5))
        ),
        "ocr": lambda: run_ocr(
            frame, text_conf=float(params.get('text_conf', 0.5))
        ),
        "segmentation": lambda: run_segmentation(
            frame, alpha=float(params.get('alpha', 0.35))
        ),
        "opencv_motion": lambda: run_opencv_motion(
            frame, state,
            motion_threshold=int(params.get('motion_threshold', 25)),
            min_area=int(params.get('min_area', 800))
        ),
    }
    
    if task in task_map:
        return task_map[task]()
    
    # Unknown task
    annotated = add_header(resize_keep_width(frame, 640), "Unknown task", task)
    return annotated, [], {
        "task": task, "event_type": "UNKNOWN_TASK",
        "severity": "ERROR", "num_records": 0,
        "explanation": f"Unknown task: {task}",
        "action_hint": "Choose a valid task from the dropdown."
    }