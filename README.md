# Lab 7 - Computer Vision Model Zoo for AIoT

Du an Lab 7 mo rong cho mon AI-IOT, giup trai nghiem nhieu nhom mo hinh thi giac may tinh trong mot dashboard FastAPI.

## Chuc nang chinh

- Detection: phat hien doi tuong.
- Tracking & Counting: theo doi va dem doi tuong.
- Pose Landmark: nhan dien khung xuong/co the.
- Hand Gesture: nhan dien ban tay/cu chi.
- Face Landmark: nhan dien khuon mat va moc diem.
- OCR: nhan dang van ban trong anh.
- Segmentation: phan doan vung anh.
- OpenCV Motion: phat hien chuyen dong.

## Cau truc thu muc

```text
lab7-main/
├── app.py
├── index.html
├── vision_engines.py
├── run_model_zoo_demo.py
├── model_zoo_config.json
├── requirements_core.txt
├── requirements_optional.txt
├── RUN_TEST_LOG.txt
├── data/
├── docs/
├── outputs/
└── .venv/
```

## Cai dat va chay

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Cai cac goi can thiet:

```bash
pip install -r requirements_core.txt
```

Chay demo kiem tra nhanh:

```bash
python run_model_zoo_demo.py
```

Chay web app:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Mo trinh duyet tai:

```text
http://127.0.0.1:8000/
```

## Thu vien tuy chon

Neu muon chay cac model nang cao hon, cai them:

```bash
pip install -r requirements_optional.txt
```

## Ghi chu

- Cac engine co co che fallback de bai lab van chay duoc khi thieu model hoac thu vien tuy chon.
- Tai lieu huong dan chi tiet nam trong thu muc `docs/`.
- Anh mau va anh demo nam trong thu muc `data/`.
- Ket qua/log demo nam trong thu muc `outputs/`.
