import cv2
import easyocr
from ultralytics import YOLO

MODEL_PATH = (
    r"C:\Users\Sanskar Pathak\OneDrive\Documents\Acadamics"
    r"\MLProject\files\runs\classify\runs\resistor"
    r"\yolov8n_resistor-2\weights\best.pt"
)

# Load models once, before opening the camera
classifier = YOLO(MODEL_PATH)
ocr = easyocr.Reader(["en"], gpu=False)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Could not open the laptop camera.")

print("Point the camera at one component. Press Q to quit.")

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read a camera frame.")
            break

        # Classify the full camera frame
        result = classifier(frame, verbose=False)[0]
        class_id = result.probs.top1
        class_name = result.names[class_id]
        confidence = float(result.probs.top1conf)

        # Read visible text from the frame
        text_results = ocr.readtext(frame)
        detected_text = " ".join(
            text for _, text, score in text_results if score >= 0.30
        )
        if not detected_text:
            detected_text = "No text read"

        cv2.putText(
            frame,
            f"Class: {class_name} ({confidence:.0%})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"OCR: {detected_text[:70]}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Resistor Classifier + OCR", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()