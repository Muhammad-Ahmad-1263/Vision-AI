# VisionAI 🎯

A real-time object detection application powered by **YOLOv8** — one of the world's fastest and most accurate computer vision models. Detects 80 types of objects live through your webcam with a clean, professional dashboard.

---

## Features

- **Real-time detection** at 30+ FPS using YOLOv8 nano model
- **80 object classes** — people, cars, phones, animals, furniture, food, and more
- **Live dashboard** — FPS counter, inference time, per-class detection counts
- **Detection history graph** — visualize activity over time
- **Adjustable confidence threshold** on the fly
- **Screenshot saving** with one keypress
- **Pause / Resume** detection anytime
- **Threaded architecture** — inference runs in background, UI stays smooth

---

## Demo

> *(Add a screenshot or GIF of the app running here)*

---

## Installation

**Requirements:** Python 3.8+

```bash
git clone https://github.com/YOUR_USERNAME/visionai.git
cd visionai
pip install -r requirements.txt
python main.py
```

The YOLOv8 model (~6MB) downloads automatically on first run.

---

## Controls

| Key | Action |
|-----|--------|
| S | Save screenshot |
| SPACE | Pause / Resume |
| C | Increase confidence threshold (+5%) |
| V | Decrease confidence threshold (-5%) |
| Q / ESC | Quit |

---

## Architecture

```
visionai/
├── main.py          # Entry point, event loop
├── detector.py      # YOLOv8 inference in background thread
├── ui.py            # Pygame rendering — camera feed, boxes, dashboard
├── requirements.txt # Dependencies
└── README.md
```

**Key design decisions:**
- Inference runs in a **daemon thread** so the UI never blocks
- Thread-safe state sharing via `threading.Lock`
- Frame scaling preserves aspect ratio regardless of window size
- Color palette is consistent per class across all frames

---

## How It Works

1. OpenCV captures frames from the webcam
2. Each frame is passed to YOLOv8 for inference
3. YOLOv8 returns bounding boxes, class labels, and confidence scores
4. Pygame renders the annotated frame + live dashboard at 60 FPS

---

## License

MIT — free to use, modify, and distribute.
