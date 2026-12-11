import cv2
import pandas as pd
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# ================= CONFIGURATION =================
# Stage 2: Your trained 52-class traffic sign classifier
CLASSIFIER_PATH = "best.pt"
LABELS_CSV = "labels.csv"

# Video settings (use 0 for webcam)
VIDEO_SOURCE = "Driving_down_highway_with_traffi…_3226b345.mp4"
OUTPUT_VIDEO = "output_detected.mp4"

DET_CONF = 0.25   # Stage 1 confidence threshold to locate sign boxes
CLS_CONF = 0.50   # Stage 2 confidence threshold to accept your sign name
SAVE_VIDEO = True
# =================================================

def run_two_stage_pipeline():
    # 1. Auto-download pretrained YOLOv8 traffic sign detector (no CLIP needed)
    detector_weights = hf_hub_download(
        repo_id="nezahatkorkmaz/traffic-sign-detection",
        filename="trafic.pt"
    )
    detector = YOLO(detector_weights)

    # 2. Load your trained Stage 2 Classifier & labels.csv mapping
    classifier = YOLO(CLASSIFIER_PATH)
    df = pd.read_csv(LABELS_CSV)
    id_to_name = dict(zip(df.iloc[:, 0].astype(str).str.strip(), df.iloc[:, 1].astype(str).str.strip()))

    # 3. Open video source
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print("❌ Error: Could not open video source.")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    writer = None
    if SAVE_VIDEO:
        writer = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    print("▶️ Running two-stage inference... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # --- STAGE 1: Detect traffic sign bounding boxes ---
        det_results = detector.predict(frame, conf=DET_CONF, verbose=False)

        for box in det_results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Add 10% padding so sign borders are preserved
            pad_x = int((x2 - x1) * 0.10)
            pad_y = int((y2 - y1) * 0.10)
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue

            # --- STAGE 2: Classify the cropped sign with your best.pt ---
            cls_results = classifier.predict(crop, verbose=False)
            top_idx = cls_results[0].probs.top1
            cls_conf = cls_results[0].probs.top1conf.item()
            folder_id = cls_results[0].names[top_idx]

            if cls_conf >= CLS_CONF:
                sign_name = id_to_name.get(folder_id, "Unknown")
                label = f"{sign_name} ({cls_conf:.0%})"
                color = (0, 255, 0)
            else:
                # Fallback to Stage 1 detector's label if below your classifier threshold
                det_cls = detector.names[int(box.cls[0])]
                label = f"{det_cls} ({float(box.conf[0]):.0%})"
                color = (0, 165, 255)

            cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), color, 2)
            cv2.putText(frame, label, (cx1, max(20, cy1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        if writer:
            writer.write(frame)

        cv2.imshow("Two-Stage Traffic Sign Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
        print(f"✅ Saved output video to: {OUTPUT_VIDEO}")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_two_stage_pipeline()
