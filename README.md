# Smart Attendance System

Simple face-recognition attendance project using OpenCV + LBPH.

## Install

```bash
pip install -r requirements.txt
```

## Run

### Option 1: Simple GUI app

```bash
python app.py
```

### Option 2: CLI menu

```bash
python main.py
```

### Option 3: Individual scripts

```bash
python capture.py --name Bhuvan --samples 30
python train.py
python recognize.py
```

## Notes

- Press `q` in camera windows to stop capture/recognition.
- Model output is saved as `trainer.yml` and label mapping in `labels.json`.
- Attendance is stored in `attendance.csv`.
