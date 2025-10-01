from ultralytics import YOLO
import cv2
import os
import time

# Load YOLOv8 face detection model
model = YOLO("yolov8n-face.pt")  # face-trained YOLO

# Folder where we save target faces
save_dir = "target_faces"
os.makedirs(save_dir, exist_ok=True)

# Open webcam
cap = cv2.VideoCapture(0)

person_name = input("Enter the name of the person: ").strip()
person_dir = os.path.join(save_dir, person_name)
os.makedirs(person_dir, exist_ok=True)

# Default prompts for different face angles and expressions
prompts = [
    "Look straight at the camera",
    "Turn your head slightly left",
    "Turn your head slightly right",
    "Look up slightly",
    "Look down slightly",
    "Smile",
    "Neutral expression"
]

count = 0
max_images_per_prompt = 3  # number of images per prompt
margin = 20  # margin around face

while True:
    for prompt in prompts:
        # Ask user if ready for this prompt
        ready = input(f"\n➡️  Next: {prompt}. Are you ready? (y/n): ").strip().lower()
        if ready != 'y':
            print(f"Skipping prompt: {prompt}")
            continue

        print(f"📸 Starting capture for: {prompt}")
        time.sleep(1)  # short delay before starting

        images_collected = 0
        while images_collected < max_images_per_prompt:
            ret, frame = cap.read()
            if not ret:
                continue

            results = model(frame)

            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Add margin
                x1 = max(0, x1 - margin)
                y1 = max(0, y1 - margin)
                x2 = min(frame.shape[1], x2 + margin)
                y2 = min(frame.shape[0], y2 + margin)

                # Crop + resize
                face_crop = frame[y1:y2, x1:x2]
                if face_crop.size == 0:
                    continue
                face_crop = cv2.resize(face_crop, (160, 160))

                # Save face
                face_path = os.path.join(person_dir, f"{person_name}_{count}.jpg")
                cv2.imwrite(face_path, face_crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                count += 1
                images_collected += 1

                # Draw bounding box + counter
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{images_collected}/{max_images_per_prompt}", 
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                if images_collected >= max_images_per_prompt:
                    break

            cv2.imshow("Face Capture", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("❌ Capture stopped by user.")
                cap.release()
                cv2.destroyAllWindows()
                exit()

    # After default prompts, ask if user wants more custom angles
    more = input("\nDo you want to capture more custom angles or expressions? (y/n): ").strip().lower()
    if more != 'y':
        break

    # Ask user for custom prompt
    custom_prompt = input("Enter description of new angle/expression: ").strip()
    prompts = [custom_prompt]  # set new prompt list

print(f"\n✅ Total images collected for {person_name}: {count}")
cap.release()
cv2.destroyAllWindows()
