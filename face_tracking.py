from ultralytics import YOLO
from deepface import DeepFace
import cv2
import numpy as np
import os
from numpy.linalg import norm
import threading
import time
from queue import Queue

# -----------------------------
# Build embeddings from saved faces
# -----------------------------
def build_embeddings(base_dir="target_faces", model_name="ArcFace"):
    target_embeddings = {}
    for person in os.listdir(base_dir):
        person_dir = os.path.join(base_dir, person)
        if os.path.isdir(person_dir):
            embeddings = []
            for img_name in os.listdir(person_dir):
                img_path = os.path.join(person_dir, img_name)
                try:
                    rep = DeepFace.represent(img_path=img_path, model_name=model_name)[0]["embedding"]
                    embeddings.append(rep)
                    print(f"✅ Embedded {img_name} for {person}")
                except Exception as e:
                    print(f"❌ Skipping {img_path}: {e}")
            if embeddings:
                target_embeddings[person] = embeddings
    print("\n✅ Built embeddings for:", list(target_embeddings.keys()))
    return target_embeddings

# -----------------------------
# Cosine similarity
# -----------------------------
def cosine_similarity(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))

# -----------------------------
# Recognize face
# -----------------------------
def recognize_face(face_crop, target_embeddings, model_name="ArcFace", threshold=0.35):
    try:
        rep = DeepFace.represent(face_crop, model_name=model_name, enforce_detection=False)[0]["embedding"]
        best_match = "Unknown"
        best_score = -1
        for person, embeddings in target_embeddings.items():
            for ref in embeddings:
                score = cosine_similarity(np.array(rep), np.array(ref))
                if score > best_score:
                    best_score = score
                    best_match = person
        if best_score > (1 - threshold):
            return best_match, best_score
        else:
            return "Unknown", best_score
    except Exception as e:
        print(f"Recognition error: {e}")
        return "Unknown", None

# -----------------------------
# Background detection thread
# -----------------------------
def detection_thread(frame_queue, result_queue, model, target_embeddings, detect_interval=5):
    frame_count = 0
    while True:
        if not frame_queue.empty():
            frame = frame_queue.get()
            frame_count += 1
            if frame_count % detect_interval == 0:
                results = model(frame)
                detections = []
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    face_crop = frame[y1:y2, x1:x2]
                    if face_crop.size == 0:
                        continue
                    face_crop = cv2.resize(face_crop, (160, 160))
                    name, _ = recognize_face(face_crop, target_embeddings)
                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    detections.append((x1, y1, x2, y2, name, color))
                result_queue.put(detections)
        time.sleep(0.01)  # prevent busy-wait

# -----------------------------
# Run face tracking
# -----------------------------
def run_face_tracking(detect_interval=30):
    # Load YOLO
    model = YOLO("yolov8n-face.pt")
    target_embeddings = build_embeddings()
    
    cap = cv2.VideoCapture(0)
    
    trackers = []  # OpenCV trackers
    boxes = []     # tracker boxes
    names = []     # recognized names
    colors = []    # bounding box colors

    # Queues for frames and detection results
    frame_queue = Queue(maxsize=1)
    result_queue = Queue(maxsize=1)

    # Start detection thread
    thread = threading.Thread(target=detection_thread, args=(frame_queue, result_queue, model, target_embeddings, detect_interval))
    thread.daemon = True
    thread.start()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Send frame to detection thread
        if frame_queue.empty():
            frame_queue.put(frame.copy())

        # Get new detections if available
        if not result_queue.empty():
            detections = result_queue.get()
            trackers.clear()
            boxes.clear()
            names.clear()
            colors.clear()
            for det in detections:
                x1, y1, x2, y2, name, color = det
                if hasattr(cv2, 'legacy'):
                    tracker = cv2.legacy.TrackerCSRT_create()
                else:
                    tracker = cv2.TrackerCSRT_create()
                tracker.init(frame, (x1, y1, x2 - x1, y2 - y1))
                trackers.append(tracker)
                boxes.append([x1, y1, x2, y2])
                names.append(name)
                colors.append(color)

        # Update trackers
        for i, tracker in enumerate(trackers):
            success, bbox = tracker.update(frame)
            if success:
                x, y, w, h = map(int, bbox)
                boxes[i] = [x, y, x + w, y + h]

        # Draw boxes
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            cv2.rectangle(frame, (x1, y1), (x2, y2), colors[i], 2)
            cv2.putText(frame, f"{names[i]}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[i], 2)

        cv2.imshow("Face Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    run_face_tracking(detect_interval=30)
