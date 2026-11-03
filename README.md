# Resistor Value Detection with YOLOv8

Pipeline: download dataset from Kaggle -> train YOLOv8 -> detect resistor values live from webcam.

## 0. Setup

```bash
pip install -r requirements.txt
```

Set up your Kaggle API credentials (needed by `kagglehub`):
- Go to https://www.kaggle.com/settings -> API -> "Create New Token" -> downloads `kaggle.json`
- Place it at `~/.kaggle/kaggle.json` (Linux/Mac) or `C:\Users\<you>\.kaggle\kaggle.json` (Windows)
- OR set env vars `KAGGLE_USERNAME` and `KAGGLE_KEY` instead of using the file

**Never paste your actual Kaggle API key into shared code, chats, or version control.**
Keep `kaggle.json` local, or use environment variables that you set outside the script.

## 1. Download the dataset

```bash
python 1_download_dataset.py
```

This downloads `eralpozcan/resistor-dataset`, copies it into `./dataset`, and prints the
folder structure so you can see how images/labels are organized.

## 2. Configure data.yaml

Open the dataset folder — it likely already contains a `data.yaml` with the correct
class names and folder layout for that specific dataset. If so, just copy it to the
project root and fix the `train:`/`val:` paths to point at `./dataset/...`.

If it doesn't ship one, copy `data.yaml.template` to `data.yaml` and edit:
- `train` / `val` paths
- `nc` (number of classes)
- `names` (the actual resistor value labels used in the dataset's label files)

## 3. Train

```bash
python 2_train.py
```

Trains YOLOv8n (nano) for 100 epochs by default. Adjust `epochs`, `batch`, `imgsz`,
and `device` in `2_train.py` to match your hardware. Best weights are saved to:

```
runs/resistor/yolov8n_resistor/weights/best.pt
```

## 4. Run live detection from your camera

```bash
python 3_detect_camera.py --weights runs/resistor/yolov8n_resistor/weights/best.pt
```

Opens your webcam, draws bounding boxes + predicted resistor value + confidence on
each frame in real time. Press `q` to quit.

## Notes / tips

- Start with `yolov8n.pt` (fastest) to confirm the pipeline works end-to-end, then
  try `yolov8s.pt` or `yolov8m.pt` for better accuracy if you have GPU headroom.
- If detections are unreliable on color-band-based resistors (vs. text-printed values),
  consider augmenting training data with varied lighting/angles — resistor color bands
  are sensitive to lighting conditions.
- `conf` threshold in step 4 controls how confident the model must be before showing
  a box — lower it if resistors aren't being detected, raise it if you get false positives.
