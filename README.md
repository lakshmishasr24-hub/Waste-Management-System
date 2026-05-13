# 🗑️ Waste Sorter — Real-Time YOLOv8 Object Detection

A real-time waste classification system that detects **dry waste**, **wet waste**, and **e-waste** from a live webcam feed using YOLOv8.

---

## 📁 Project Structure

```
waste-sorter/
├── dataset/
│   ├── data.yaml              ← Dataset config (classes, paths)
│   ├── images/
│   │   ├── train/             ← Training images
│   │   └── val/               ← Validation images
│   └── labels/
│       ├── train/             ← Training labels (YOLO format)
│       └── val/               ← Validation labels (YOLO format)
├── weights/                   ← Trained model checkpoints
├── requirements.txt
├── train.py                   ← Fine-tune YOLOv8
├── detect_live.py             ← Real-time webcam inference
├── utils.py                   ← Drawing & FPS helpers
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Your Dataset

Place your images and YOLO-format label files into the `dataset/` folder following the structure above.

### 3. Train the Model

```bash
python train.py --epochs 50 --batch-size 16
```

### 4. Run Real-Time Detection

```bash
python detect_live.py
```

Press **q** or **ESC** to quit.

---

## 📋 Dataset Format (YOLO)

### Images

Place `.jpg` or `.png` images in:
- `dataset/images/train/` — training set
- `dataset/images/val/` — validation set

### Labels

For **every** image, create a `.txt` file with the **same filename** in the corresponding labels folder:
- `dataset/labels/train/`
- `dataset/labels/val/`

### Label File Format

Each line in a `.txt` label file represents **one** bounding box:

```
<class_id> <x_center> <y_center> <width> <height>
```

| Field       | Description                                      |
|-------------|--------------------------------------------------|
| `class_id`  | Integer class index (see table below)            |
| `x_center`  | Horizontal center of the box, normalized [0, 1]  |
| `y_center`  | Vertical center of the box, normalized [0, 1]    |
| `width`     | Box width, normalized [0, 1]                     |
| `height`    | Box height, normalized [0, 1]                    |

### Class Mapping

| ID | Class Name   | Description                                      |
|----|-------------|--------------------------------------------------|
| 0  | `dry_waste`  | Paper, cardboard, plastic bottles, wrappers      |
| 1  | `wet_waste`  | Food scraps, fruit peels, organic matter         |
| 2  | `e_waste`    | Batteries, cables, circuit boards, old phones    |

### Example Label File (`photo_001.txt`)

```
0 0.512 0.347 0.210 0.185
2 0.781 0.623 0.098 0.142
```

This means the image contains:
- A **dry_waste** object centered at (51.2%, 34.7%) with size (21.0% × 18.5%)
- An **e_waste** object centered at (78.1%, 62.3%) with size (9.8% × 14.2%)

---

## ⚙️ Configuration — `data.yaml`

The provided `dataset/data.yaml` is pre-configured:

```yaml
path: .
train: images/train
val: images/val

nc: 3
names:
  0: dry_waste
  1: wet_waste
  2: e_waste
```

Edit the `path` field if your dataset lives elsewhere.

---

## 🎛️ CLI Arguments

### `train.py`

| Flag            | Default       | Description                    |
|-----------------|---------------|--------------------------------|
| `--model`       | `yolov8n.pt`  | Base model to fine-tune        |
| `--epochs`      | `50`          | Training epochs                |
| `--batch-size`  | `16`          | Mini-batch size                |
| `--imgsz`       | `640`         | Input image resolution         |
| `--device`      | auto          | `0` for GPU, `cpu` for CPU     |
| `--workers`     | `4`           | DataLoader threads             |

### `detect_live.py`

| Flag         | Default             | Description                     |
|--------------|---------------------|---------------------------------|
| `--weights`  | `weights/best.pt`   | Model weights path              |
| `--camera`   | `0`                 | Webcam index                    |
| `--conf`     | `0.5`               | Confidence threshold            |
| `--imgsz`    | `640`               | Inference resolution            |

---

## 🎨 Detection Colors

| Class        | Color  |
|-------------|--------|
| `dry_waste` | 🔵 Blue   |
| `wet_waste` | 🟢 Green  |
| `e_waste`   | 🔴 Red    |

---

## 📌 Tips

- **No GPU?** Training will be slower but works fine on CPU. Use `--device cpu`.
- **No custom dataset?** `detect_live.py` auto-falls back to the COCO-pretrained `yolov8n.pt` — it will detect common objects (not waste classes) but proves the pipeline works.
- **Labeling tool:** Use [LabelImg](https://github.com/heartexlabs/labelImg) or [Roboflow](https://roboflow.com) to annotate your images in YOLO format.
