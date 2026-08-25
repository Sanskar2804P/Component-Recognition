from ultralytics import YOLO
import sys

model = YOLO(
    r"C:\Users\Sanskar Pathak\OneDrive\Documents\MLProject\files\runs\classify\train\weights\best.pt"
)

if len(sys.argv) < 2:
    print("Please provide an image path.")
    print("Example:")
    print(r'python test_model.py "C:\path\to\image.jpg"')
    sys.exit()

image = sys.argv[1]

results = model(image)

for result in results:
    top1_index = result.probs.top1
    confidence = result.probs.top1conf.item()
    class_name = result.names[top1_index]

    print("\nPrediction:")
    print("Class:", class_name)
    print("Confidence:", round(confidence * 100, 2), "%")