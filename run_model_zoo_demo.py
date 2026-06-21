from pathlib import Path
import json
import time
from typing import Dict, Any

import cv2
import numpy as np

from vision_engines import ZooState, run_task

BASE = Path(__file__).resolve().parent
OUT = BASE / 'outputs'
CAP = BASE / 'data' / 'captures'
SAMPLE = BASE / 'data' / 'sample_images'
for d in [OUT, CAP, SAMPLE]:
    d.mkdir(parents=True, exist_ok=True)

# -------------------------------
# Cấu hình tham số mẫu cho từng task
# (giống với default trong app.py nhưng có thể tùy chỉnh)
# -------------------------------
TASK_PARAMS_SAMPLE = {
    'detection': {'conf': 0.35, 'classes': '', 'model_path': 'yolov8n.pt'},
    'tracking_counting': {'line_ratio': 0.55, 'min_area': 1000},
    'pose_landmark': {'min_conf': 0.5},
    'hand_gesture': {'min_conf': 0.5},
    'face_landmark': {'min_conf': 0.5},
    'ocr': {'text_conf': 0.5},
    'segmentation': {'alpha': 0.35},
    'opencv_motion': {'motion_threshold': 25, 'min_area': 800}
}

def make_sample_frame(i: int = 0) -> np.ndarray:
    """Tạo frame mẫu với các đối tượng khác nhau cho mỗi task."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = (35, 42, 54)
    cv2.putText(img, 'AIOT LAB 7 MODEL ZOO', (95, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (240,240,240), 2)
    # Hình chữ nhật di chuyển
    cv2.rectangle(img, (90+i*10, 150), (220+i*10, 310), (70, 170, 255), -1)
    # Hình tròn di chuyển
    cv2.circle(img, (445-i*6, 250), 72, (80, 220, 130), -1)
    # Văn bản cho OCR
    cv2.putText(img, 'OCR TEST 123', (190, 420), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (255,255,255), 2)
    # Thêm vài chi tiết cho tracking, pose, v.v.
    return img

def main():
    tasks = ['detection','tracking_counting','pose_landmark','hand_gesture','face_landmark','ocr','segmentation','opencv_motion']
    state = ZooState()
    report = []
    overall_status = "PASS"
    errors = []

    for idx, task in enumerate(tasks):
        frame = make_sample_frame(idx)
        raw_path = SAMPLE / f'sample_{idx}_{task}.jpg'
        cv2.imwrite(str(raw_path), frame)
        
        params = TASK_PARAMS_SAMPLE.get(task, {})
        # Thêm task vào params để logging (không ảnh hưởng đến inference)
        t0 = time.perf_counter()
        try:
            annotated, records, event = run_task(task, frame, state=state, **params)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            success = True
        except Exception as e:
            # Nếu lỗi, dùng frame giả để ghi log lỗi
            annotated = frame.copy()
            cv2.putText(annotated, f'ERROR: {str(e)[:60]}', (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
            records = []
            event = {'event_type': 'ERROR', 'severity': 'ERROR', 'explanation': str(e)}
            elapsed_ms = (time.perf_counter() - t0) * 1000
            success = False
            errors.append(f'{task}: {str(e)}')
            overall_status = "FAIL"

        out_path = CAP / f'demo_{task}.jpg'
        cv2.imwrite(str(out_path), annotated)
        
        report.append({
            'task': task,
            'params': params,
            'output_image': str(out_path.relative_to(BASE)),
            'num_records': len(records),
            'event_type': event.get('event_type'),
            'severity': event.get('severity'),
            'elapsed_ms': round(elapsed_ms, 2),
            'success': success,
            'record_sample': records[:3] if records else []  # Lưu vài record mẫu
        })
        print(f'✅ {task} | records: {len(records)} | elapsed: {elapsed_ms:.2f}ms')

    # Lưu báo cáo JSON
    report_path = OUT / 'model_zoo_demo_report.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    
    # Ghi RUN_TEST_LOG
    log_path = BASE / 'RUN_TEST_LOG.txt'
    if overall_status == "PASS":
        log_content = 'LOCAL_PIPELINE_TEST_PASS\nAll model zoo demo tasks ran with fallback-safe engines.\n'
    else:
        log_content = 'LOCAL_PIPELINE_TEST_FAIL\nErrors occurred:\n' + '\n'.join(errors) + '\n'
    log_path.write_text(log_content, encoding='utf-8')
    
    print('\n' + '='*50)
    print(f'Overall status: {overall_status}')
    print(f'Report saved to {report_path}')
    if errors:
        print('Errors:')
        for e in errors:
            print(f'  - {e}')
    else:
        print('All tasks completed successfully.')

if __name__ == '__main__':
    main()