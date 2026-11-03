import json
import queue
import re
import sys
import threading
from pathlib import Path

import cv2
import easyocr
import pyttsx3
from ultralytics import YOLO

# SpeechRecognition expects the module name `pyaudio`. PyAudioWPatch provides
# the same standard audio API and has Windows wheels for Python 3.14.
try:
    import pyaudio  # noqa: F401
except ImportError:
    import pyaudiowpatch as pyaudio
    sys.modules["pyaudio"] = pyaudio

import speech_recognition as sr


# Keep this script and components_ocr.json in the same folder.
SCRIPT_DIR = Path(__file__).resolve().parent
CATALOG_PATH = SCRIPT_DIR / "components_ocr.json"

# Update this if your trained weights are saved elsewhere.
MODEL_PATH = Path(
    r"C:\Users\Sanskar Pathak\OneDrive\Documents\Acadamics\MLProject\files"
    r"\runs\classify\runs\resistor\yolov8n_resistor-2\weights\best.pt"
)

OCR_MIN_CONFIDENCE = 0.25
RESISTOR_CONFIDENCE_THRESHOLD = 0.50


def normalize(text: str) -> str:
    text = text.upper().replace("µ", "U").replace("μ", "U")
    text = text.replace("Ω", "OHM").replace("Ω", "OHM").replace("Μ", "M")
    return re.sub(r"[^A-Z0-9.]", "", text)


def load_catalog() -> list[dict]:
    with CATALOG_PATH.open("r", encoding="utf-8-sig") as file:
        return json.load(file)["components"]


def component_terms(component: dict) -> list[str]:
    terms = [component.get("name", "")]
    for key in (
        "aliases",
        "listed_values_as_read",
        "listed_part_numbers_as_read",
        "listed_ratings_as_read",
    ):
        values = component.get(key, [])
        if isinstance(values, list):
            terms.extend(str(value) for value in values)
    return [term for term in terms if term]


def find_component(ocr_texts: list[str], catalog: list[dict]):
    matches = []
    # Join OCR boxes first: capacitor markings such as "220", "35V", "VT"
    # may be returned as separate boxes. Avoid matching a short fragment like
    # "220" against a longer, unrelated catalog value.
    combined_read = normalize(" ".join(ocr_texts))
    if not combined_read:
        return None, None
    for text in ocr_texts:
        for component in catalog:
            for term in component_terms(component):
                key = normalize(term)
                if len(key) >= 3 and key in combined_read:
                    matches.append((len(key), component, text))
    if not matches:
        return None, None
    matches.sort(key=lambda row: row[0], reverse=True)
    return matches[0][1], matches[0][2]


def speak(engine, message: str):
    print("VOICE:", message)
    engine.say(message)
    engine.runAndWait()


def voice_listener(command_queue: queue.Queue, stop_event: threading.Event):
    """Listen for commands in the background; Google speech recognition needs internet."""
    recognizer = sr.Recognizer()
    try:
        microphone = sr.Microphone()
        with microphone as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.8)
        command_queue.put(("status", "Microphone ready. Say 'Hey Dolo, scan component' or 'Dolo, quit camera'."))

        def callback(recognizer, audio):
            try:
                phrase = recognizer.recognize_google(audio).lower().strip()
                print("Heard:", phrase)
                words = set(re.findall(r"[a-z]+", phrase))
                wake_word_heard = "dolo" in words or "dollo" in words
                if wake_word_heard and "quit" in words and "camera" in words:
                    command_queue.put(("quit", phrase))
                    stop_event.set()
                elif wake_word_heard and "scan" in words and "component" in words:
                    command_queue.put(("scan", phrase))
            except sr.UnknownValueError:
                pass
            except sr.RequestError as exc:
                command_queue.put(("error", f"Speech recognition service error: {exc}"))

        stop_listening = recognizer.listen_in_background(
            microphone, callback, phrase_time_limit=4
        )
        while not stop_event.wait(0.2):
            pass
        stop_listening(wait_for_stop=False)
    except (OSError, AttributeError) as exc:
        command_queue.put(
            ("error", f"Microphone unavailable. Check microphone/PyAudio setup. Details: {exc}")
        )
        stop_event.set()


def make_speech_summary(component: dict) -> str:
    parts = [component.get("name", "Component found")]
    values = component.get("listed_values_as_read")
    if not values:
        values = component.get("listed_part_numbers_as_read")
    if not values:
        values = component.get("listed_ratings_as_read")
    if values:
        parts.append("Listed values: " + ", ".join(values[:5]))
    if component.get("information"):
        parts.append(component["information"])
    if component.get("safety_note"):
        parts.append("Safety note: " + component["safety_note"])
    return ". ".join(parts)


def overlay_lines(frame, lines: list[str], y_start: int, color):
    height, width = frame.shape[:2]
    max_chars = max(24, (width - 30) // 10)
    rows = []
    for line in lines:
        line = str(line)
        while len(line) > max_chars:
            rows.append(line[:max_chars])
            line = line[max_chars:]
        if line:
            rows.append(line)
    for index, row in enumerate(rows[:8]):
        y = min(y_start + index * 25, height - 8)
        cv2.putText(frame, row, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, row, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)


def draw_glass_panel(frame, x1, y1, x2, y2, fill=(10, 14, 29), alpha=0.84, edge=(220, 65, 255)):
    """Add a translucent dark panel with a neon edge without altering the camera logic."""
    height, width = frame.shape[:2]
    x1, x2 = max(0, x1), min(width - 1, x2)
    y1, y2 = max(0, y1), min(height - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return
    layer = frame.copy()
    cv2.rectangle(layer, (x1, y1), (x2, y2), fill, -1)
    cv2.addWeighted(layer, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), edge, 1, cv2.LINE_AA)


def wrap_ui_text(text: str, max_chars: int) -> list[str]:
    rows, row = [], ""
    for word in str(text).split():
        candidate = f"{row} {word}".strip()
        if len(candidate) > max_chars and row:
            rows.append(row)
            row = word
        else:
            row = candidate
    if row:
        rows.append(row)
    return rows


def render_ui(frame, status: str, ocr_text: str, info_lines: list[str], classifier_line: str):
    """Render a neon HUD using the existing status and OCR/model results."""
    height, width = frame.shape[:2]
    scale = max(0.55, min(0.92, width / 900))
    cyan = (255, 238, 70)
    magenta = (255, 75, 230)
    green = (75, 255, 135)
    white = (245, 248, 255)
    muted = (170, 190, 210)
    font = cv2.FONT_HERSHEY_DUPLEX

    # Top title bar
    draw_glass_panel(frame, 0, 0, width, 66, fill=(8, 10, 24), alpha=0.9)
    cv2.putText(frame, "DOLO", (16, 31), font, 0.78 * scale, magenta, 2, cv2.LINE_AA)
    cv2.putText(frame, "COMPONENT VISION", (94, 30), font, 0.46 * scale, cyan, 1, cv2.LINE_AA)
    cv2.putText(frame, "VOICE ACTIVATED  /  OCR INTELLIGENCE", (17, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.34 * scale, muted, 1, cv2.LINE_AA)

    # Right-side result panel; the left side remains the live camera view.
    panel_left = int(width * 0.49)
    panel_left = min(panel_left, width - 230)
    panel_top = 80
    panel_bottom = height - 54
    draw_glass_panel(frame, panel_left, panel_top, width - 12, panel_bottom, alpha=0.86)
    x = panel_left + 14
    max_chars = max(18, int((width - panel_left - 42) / (8.5 * scale)))
    y = panel_top + 26

    cv2.putText(frame, "SCAN CONSOLE", (x, y), font, 0.43 * scale, magenta, 1, cv2.LINE_AA)
    y += 26
    state_color = green if "match" in status.lower() or "ready" in status.lower() else (0, 185, 255)
    cv2.circle(frame, (x + 5, y - 5), max(3, int(4 * scale)), state_color, -1, cv2.LINE_AA)
    for row in wrap_ui_text(status, max_chars)[:2]:
        cv2.putText(frame, row, (x + 14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36 * scale, state_color, 1, cv2.LINE_AA)
        y += int(17 * scale)

    y += 8
    cv2.putText(frame, "OCR TEXT", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.34 * scale, muted, 1, cv2.LINE_AA)
    y += 19
    for row in wrap_ui_text(ocr_text or "Waiting for scan command", max_chars)[:3]:
        cv2.putText(frame, row, (x, y), font, 0.40 * scale, cyan, 1, cv2.LINE_AA)
        y += int(19 * scale)

    y += 5
    cv2.line(frame, (x, y), (width - 25, y), (115, 70, 145), 1, cv2.LINE_AA)
    y += 22
    if info_lines:
        cv2.putText(frame, "COMPONENT DETAILS", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.34 * scale, magenta, 1, cv2.LINE_AA)
        y += 21
        for index, detail in enumerate(info_lines):
            color = white if index == 0 else green if str(detail).startswith("Listed:") else muted
            rows = wrap_ui_text(detail, max_chars)
            for row in rows[:2]:
                if y > panel_bottom - 10:
                    break
                cv2.putText(frame, row, (x, y), cv2.FONT_HERSHEY_SIMPLEX, (0.40 if index == 0 else 0.33) * scale, color, 1, cv2.LINE_AA)
                y += int((19 if index == 0 else 16) * scale)
    else:
        cv2.putText(frame, "NO RESULT YET", (x, y), font, 0.45 * scale, white, 1, cv2.LINE_AA)
        y += 24
        for row in wrap_ui_text("Say: Hey Dolo, scan component", max_chars)[:2]:
            cv2.putText(frame, row, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.34 * scale, muted, 1, cv2.LINE_AA)
            y += int(17 * scale)

    if classifier_line:
        draw_glass_panel(frame, 14, height - 92, panel_left - 10, height - 62, fill=(8, 18, 22), alpha=0.82, edge=(80, 220, 90))
        cv2.putText(frame, classifier_line[:52], (23, height - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.36 * scale, green, 1, cv2.LINE_AA)

    # Command ribbon
    draw_glass_panel(frame, 0, height - 48, width, height, fill=(7, 10, 22), alpha=0.93, edge=(90, 80, 155))
    cv2.putText(frame, "HEY DOLO, SCAN COMPONENT", (14, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.37 * scale, cyan, 1, cv2.LINE_AA)
    command = "DOLO, QUIT CAMERA   |   Q: EXIT"
    text_width = cv2.getTextSize(command, cv2.FONT_HERSHEY_SIMPLEX, 0.35 * scale, 1)[0][0]
    cv2.putText(frame, command, (max(14, width - text_width - 14), height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * scale, magenta, 1, cv2.LINE_AA)


def main():
    if not CATALOG_PATH.is_file():
        raise FileNotFoundError(f"Catalog not found: {CATALOG_PATH}. Keep it beside this script.")
    catalog = load_catalog()

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {MODEL_PATH}. Update MODEL_PATH in this script.")
    classifier = YOLO(str(MODEL_PATH))
    ocr_reader = easyocr.Reader(["en"], gpu=False)
    speaker = pyttsx3.init()
    speaker.setProperty("rate", 165)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Could not open the laptop camera.")

    commands = queue.Queue()
    stop_event = threading.Event()
    listener_thread = threading.Thread(
        target=voice_listener, args=(commands, stop_event), daemon=True
    )
    listener_thread.start()

    current_status = "Starting microphone..."
    current_ocr_text = "Say 'Hey Dolo, scan component'"
    current_info_lines = []
    last_classifier_line = ""
    speak(speaker, "Camera is ready. Say Hey Dolo, scan component to identify a marked part. Say Dolo, quit camera to exit.")

    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                current_status = "Could not read camera frame"
                break

            while not commands.empty():
                kind, payload = commands.get()
                if kind == "status":
                    current_status = payload
                    print(payload)
                elif kind == "error":
                    current_status = payload
                    print(payload)
                    speak(speaker, "There is a microphone or speech recognition problem. Check the terminal message.")
                elif kind == "quit":
                    stop_event.set()
                    break
                elif kind == "scan":
                    current_status = "Scanning component text..."
                    print("Voice command:", payload)

                    # OCR and classification run only after the spoken scan command.
                    read_results = ocr_reader.readtext(frame)
                    texts = [
                        text.strip()
                        for _, text, confidence in read_results
                        if confidence >= OCR_MIN_CONFIDENCE and text.strip()
                    ]
                    current_ocr_text = " ".join(texts) if texts else "No readable text found"
                    component, matched_text = find_component(texts, catalog)

                    classifier_result = classifier(frame, verbose=False)[0]
                    resistor_name = None
                    resistor_confidence = 0.0
                    if classifier_result.probs is not None:
                        class_id = classifier_result.probs.top1
                        resistor_confidence = float(classifier_result.probs.top1conf)
                        resistor_name = classifier_result.names[class_id]
                        last_classifier_line = (
                            f"YOLO resistor class: {resistor_name} ({resistor_confidence:.0%})"
                        )

                    if component:
                        current_status = f"Matched OCR text: {matched_text}"
                        current_info_lines = [
                            component.get("name", "Component"),
                            "Category: " + component.get("category", "unknown"),
                        ]
                        values = component.get("listed_values_as_read")
                        if not values:
                            values = component.get("listed_part_numbers_as_read")
                        if not values:
                            values = component.get("listed_ratings_as_read")
                        if values:
                            current_info_lines.append("Listed: " + ", ".join(values[:5]))
                        current_info_lines.append(component.get("information", ""))
                        if component.get("safety_note"):
                            current_info_lines.append("Safety: " + component["safety_note"])
                        print("\n" + current_status)
                        print(make_speech_summary(component))
                        speak(speaker, make_speech_summary(component))
                    else:
                        # Resistors are intentionally absent from the OCR catalog.
                        # On an OCR miss, use the trained YOLO classifier instead.
                        if resistor_name and resistor_confidence >= RESISTOR_CONFIDENCE_THRESHOLD:
                            current_status = f"YOLO resistor match: {resistor_name} ({resistor_confidence:.0%})"
                            current_info_lines = [
                                f"Resistor class: {resistor_name}",
                                f"YOLO confidence: {resistor_confidence:.1%}",
                                "Identified by the trained YOLO image classifier.",
                            ]
                            print(current_status)
                            speak(
                                speaker,
                                f"Resistor detected. The classifier predicts {resistor_name} "
                                f"with {resistor_confidence:.0%} confidence.",
                            )
                        else:
                            current_status = "No confident resistor prediction or OCR catalog match."
                            current_info_lines = []
                            print(current_status, "OCR read:", current_ocr_text)
                            speak(
                                speaker,
                                "I could not confidently identify this component. Show one component clearly, "
                                "improve lighting and focus, then say Hey Dolo, scan component again.",
                            )

            render_ui(frame, current_status, current_ocr_text, current_info_lines, last_classifier_line)

            cv2.imshow("Voice Command + Component OCR", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                stop_event.set()
                break
    finally:
        stop_event.set()
        cap.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        listener_thread.join(timeout=1)


if __name__ == "__main__":
    main()
