from ultralytics import YOLO

def main():
    model = YOLO("yolov8n-cls.pt")

    model.train(
        data="dataset",
        epochs=100,
        imgsz=224,
        batch=16,
        patience=20,
        project="runs/resistor",
        name="yolov8n_resistor",
        device=0,  # NVIDIA GPU
    )

    metrics = model.val()
    print(metrics)

    best_path = model.trainer.best
    print(f"\nBest weights saved at: {best_path}")
    print("Use this path in your camera script.")

if __name__ == "__main__":
    main()