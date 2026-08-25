import cv2
from ultralytics import YOLO

# ==============================
# 1. Load trained YOLO model
# ==============================

model = YOLO(
    r"C:\Users\Sanskar Pathak\OneDrive\Documents\MLProject\files\runs\classify\train\weights\best.pt"
)

# ==============================
# 2. Open laptop camera
# ==============================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Could not open laptop camera.")
    exit()

print("Camera started.")
print("Point the camera at a resistor.")
print("Press Q to quit.")

# ==============================
# 3. Live detection
# ==============================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read camera frame.")
        break

    # YOLO classification
    results = model(frame, verbose=False)

    result = results[0]

    # Get prediction
    top1_index = result.probs.top1
    confidence = result.probs.top1conf.item()
    class_name = result.names[top1_index]

    confidence_percent = confidence * 100

    # ==============================
    # 4. Display prediction
    # ==============================

    if confidence_percent >= 50:

        text = f"{class_name}  {confidence_percent:.1f}%"

        cv2.putText(
            frame,
            text,
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "Uncertain",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # ==============================
    # 5. Show camera
    # ==============================

    cv2.imshow("AI Resistor Detection", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==============================
# 6. Release camera
# ==============================

cap.release()
cv2.destroyAllWindows()