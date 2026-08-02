<div align="center">

# 🦾 Manga AI Detector (YOLOv11)

<img src="https://img.shields.io/badge/YOLO-v11-00FFFF?style=for-the-badge&logo=ultralytics&logoColor=white" />
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
<img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=for-the-badge" />

A custom fine-tuned **YOLOv11** object detection model engineered for **manga, manhwa, and comic book document analysis**.

</div>

---

# 🔍 Features

This model is fine-tuned to detect **4 structural elements** found in manga and comic pages:

| Class | Description |
|-------|-------------|
| 🖼️ **Panels** | Individual comic frames and borders |
| 💬 **Speech Bubbles** | Speech, thought, and dialogue containers |
| 📝 **Text** | Printed dialogue and captions |
| 💥 **SFX** | Stylized sound effects and lettering |

---
## 🖼️ Visual Results

| Input Page | Detections Output |
| :---: | :---: |
| <img src="assets/manga_input.jpg" width="400"> | <img src="assets/manga_output.jpg" width="400"> |
---
# 💻 Hardware Requirements

## Minimum (Inference)

- CPU: Quad-Core Intel or AMD Processor
- RAM: 8 GB
- GPU: Optional
  - NVIDIA GTX 1050 / GTX 1650 (4 GB VRAM recommended)
- Storage: 2 GB free space

## Recommended (Training)

- CPU: 8-Core Intel or AMD Processor
- RAM: 16 GB+
- GPU:
  - NVIDIA RTX 3060 / RTX 4060 or newer
  - 8 GB+ VRAM
- CUDA:
  - CUDA 11.8 or CUDA 12.x

---

# ⚙️ Installation

## Clone the Repository

```bash
git clone https://github.com/nonillion-studios/Manga-AI-detector.git
cd Manga-AI-detector
```

## Install Dependencies

Python **3.8+** is required.

```bash
pip install -r requirements.txt
```

---

# 📂 Repository Layout

```
Manga-AI-detector/
├── best.pt
├── inference.py
├── inpaint.py
├── app.py
├── train.py
├── requirements.txt
├── LICENSE
├── README.md
└── .gitignore
```

| File | Description |
|------|-------------|
| `best.pt` | Fine-tuned YOLOv11 weights |
| `inference.py` | Batch inference helper |
| `inpaint.py` | Text removal via YOLO detection + inpainting (CLI) |
| `app.py` | Desktop GUI for text removal |
| `train.py` | Fine-tuning script |
| `requirements.txt` | Python dependencies |
| `LICENSE` | Apache License 2.0 |
| `README.md` | Documentation |

---

# 🚀 Inference

## Option 1 — Python Script

```bash
python inference.py --source "path/to/manga_page.jpg" --conf 0.25 --save
```

---

## Option 2 — Ultralytics CLI

```bash
yolo detect predict \
    model=best.pt \
    source="path/to/manga_page.jpg" \
    conf=0.25 \
    save=True
```

---

## Option 3 — Python API

```python
from ultralytics import YOLO

# Load model
model = YOLO("best.pt")

# Run prediction
results = model.predict(
    source="manga_page.png",
    conf=0.25
)

# Display results
for result in results:
    result.show()
```

---

# 🧹 Text Removal (Inpainting)

Automatically detects `text` (and optionally `sfx`) regions with the YOLOv11 **segmentation** model — using its actual polygon masks, not bounding boxes — and removes them using a **manga/anime fine-tuned [LaMa](https://github.com/advimman/lama)** checkpoint ([anime-manga-big-lama](https://github.com/Sanster/models/releases/tag/AnimeMangaInpainting), trained on ~300k manga/anime images), which reconstructs line art and screentones far more convincingly than generic LaMa or classical OpenCV inpainting. Useful for cleaning pages before typesetting a translation.

The checkpoint (`anime-manga-big-lama.pt`, ~200 MB) is downloaded automatically on first run and cached under `~/.cache/torch/hub/checkpoints/`.

```bash
python inpaint.py --source "path/to/manga_page.jpg" --conf 0.25 --classes text --save-mask
```

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | *required* | Path to input manga image or directory |
| `--conf` | `0.25` | YOLO confidence threshold |
| `--classes` | `text` | Comma-separated class names to remove (`text`, `sfx`, or both) |
| `--padding` | `3` | Pixels to grow each mask by (dilation) before inpainting |
| `--out` | `runs/inpaint` | Output directory for cleaned images |
| `--save-mask` | off | Also save the segmentation mask used for inpainting |

Cleaned images are saved as `<name>_clean.png` in the output directory.

## GUI

For a point-and-click workflow, use the desktop app instead:

```bash
python app.py
```

1. Pick **CPU** or **GPU** (GPU only shown if CUDA is available).
2. Choose a single image or a whole folder.
3. Adjust the YOLO **confidence** slider.
4. Choose what to remove: **Text only**, **SFX only**, or **Text + SFX**.
5. Click **Run**, preview the cleaned page(s), then **Export** to save them to a folder.

---

# 🎯 Fine-Tuning

## Step 1 — Create `data.yaml`

```yaml
path: ./dataset

train: images/train
val: images/val

names:
  0: panel
  1: bubble
  2: text
  3: sfx
```

---

## Step 2 — Train Using Python

```python
from ultralytics import YOLO

# Load pretrained weights
model = YOLO("best.pt")

# Continue training
model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    device=0
)
```

---

## Or Train via CLI

```bash
yolo detect train \
    model=best.pt \
    data=data.yaml \
    epochs=50 \
    imgsz=640 \
    batch=16
```

---

# 📊 Supported Classes

| ID | Class |
|----|-------|
| 0 | Panel |
| 1 | Bubble |
| 2 | Text |
| 3 | SFX |

---

# 📦 Requirements

Main dependencies include:

- Python 3.8+
- Ultralytics YOLO
- PyTorch
- OpenCV
- NumPy

Install everything with:

```bash
pip install -r requirements.txt
```

---
## 🐳 Docker Setup & Usage

If you prefer using Docker to avoid environment and dependency issues:

### 1. Build the Docker Image

```bash
docker build -t manga-ai-detector .
```
--- 

### 2. Run Inference with Docker
Mount your local directory containing images to run inference on them:

```bash
docker run --rm \
  -v $(pwd)/data:/app/data \
  manga-ai-detector --source /app/data/manga_page.jpg --save
```
---
# 🤝 Contributing

Contributions are welcome!

If you'd like to improve the model or documentation:

1. Fork the repository.
2. Create a feature branch.
3. Commit your changes.
4. Open a Pull Request.

Bug reports and feature requests are also appreciated via GitHub Issues.

---

# 📄 License

This project is licensed under the **Apache License 2.0**.

You are free to use, modify, distribute, and incorporate this project into commercial or open-source software, provided that you comply with the terms of the Apache License 2.0.

For full license text, see the **LICENSE** file.

---

# 👤 Author

**Nonillion Studios**
**by : Mohamed M.Hamdy**
If you find this project useful, consider giving it a ⭐ on GitHub.

GitHub: https://github.com/nonillion-studios
