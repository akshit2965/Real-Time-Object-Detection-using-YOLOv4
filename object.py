from pathlib import Path
import argparse
import platform
import sys
import time

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "yolov4.weights"
CONFIG_PATH = BASE_DIR / "yolov4.cfg"
CLASSES_PATH = BASE_DIR / "coco.names"
CONFIDENCE_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4
FRAME_SKIP = 2


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path.name}. Place it in {BASE_DIR}."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time YOLOv4 detection")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    args = parser.parse_args()
    for path in (WEIGHTS_PATH, CONFIG_PATH, CLASSES_PATH):
        require_file(path)

    net = cv2.dnn.readNet(str(WEIGHTS_PATH), str(CONFIG_PATH))
    with CLASSES_PATH.open(encoding="utf-8") as names_file:
        classes = [line.strip() for line in names_file if line.strip()]

    layer_names = net.getLayerNames()
    output_layers = [
        layer_names[index - 1]
        for index in net.getUnconnectedOutLayers().flatten()
    ]
    colors = np.random.default_rng(42).integers(0, 256, size=(len(classes), 3))

    backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        cap.release()
        raise ConnectionError(
            f"Unable to open webcam {args.camera}. Check camera permissions and index."
        )

    frame_id = 0
    failed_reads = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                failed_reads += 1
                if failed_reads >= 30:
                    raise RuntimeError(
                        "Could not read webcam frames. On macOS, enable Camera access "
                        "for your terminal or IDE in System Settings > Privacy & Security > Camera, "
                        "then restart it. Close other camera apps or try --camera 1."
                    )
                time.sleep(0.1)
                continue
            failed_reads = 0

            frame_id += 1
            if frame_id % FRAME_SKIP:
                continue

            height, width = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(
                frame, 1 / 255.0, (416, 416), swapRB=True, crop=False
            )
            net.setInput(blob)
            outputs = net.forward(output_layers)

            boxes, confidences, class_ids = [], [], []
            for output in outputs:
                for detection in output:
                    scores = detection[5:]
                    class_id = int(np.argmax(scores))
                    confidence = float(detection[4] * scores[class_id])
                    if confidence < CONFIDENCE_THRESHOLD:
                        continue

                    center_x, center_y = (detection[:2] * [width, height]).astype(int)
                    box_width, box_height = (detection[2:4] * [width, height]).astype(int)
                    x = max(0, center_x - box_width // 2)
                    y = max(0, center_y - box_height // 2)
                    boxes.append([x, y, box_width, box_height])
                    confidences.append(confidence)
                    class_ids.append(class_id)

            indexes = cv2.dnn.NMSBoxes(
                boxes, confidences, CONFIDENCE_THRESHOLD, NMS_THRESHOLD
            )
            if len(indexes) > 0:
                for index in indexes.flatten():
                    x, y, box_width, box_height = boxes[index]
                    class_id = class_ids[index]
                    color = tuple(int(value) for value in colors[class_id])
                    label = f"{classes[class_id]}: {confidences[index]:.2f}"
                    cv2.rectangle(frame, (x, y), (x + box_width, y + box_height), color, 2)
                    cv2.putText(
                        frame, label, (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, 2,
                    )

            cv2.imshow("YOLOv4 Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (ConnectionError, FileNotFoundError, RuntimeError, cv2.error) as error:
        sys.exit(f"Error: {error}")
