"""
Step 2: Train YOLOv8 on the resistor dataset.

pip install ultralytics

IMPORTANT: Before running, make sure data.yaml (see data.yaml.template) points to
your actual train/val image folders and lists the correct resistor classes.
The Kaggle dataset (eralpozcan/resistor-dataset) usually already ships a data.yaml
inside the downloaded folder — check there first and just fix the `train`/`val`
paths instead of writing your own from scratch.
"""

from ultralytics import YOLO

def main():
    # Start from a pretrained YOLOv8 checkpoint (nano = fastest, good for a first run)
    model = YOLO("yolov8n.pt")   # try yolov8s.pt for better accuracy once things work

    results = model.train(
        data="data.yaml",        # path to your dataset config
        epochs=100,
        imgsz=640,
        batch=16,
        patience=20,              # early stopping
        project="runs/resistor",
        name="yolov8n_resistor",
        device="cpu",                 # GPU index; use "cpu" if no GPU available
    )

    # Validate on the val/test split
    metrics = model.val()
    print(metrics)

    # Export best weights for easy reuse
    best_path = model.trainer.best  # path to best.pt
    print(f"\nBest weights saved at: {best_path}")
    print("Use this path in 3_detect_camera.py")

if __name__ == "__main__":
    main()
