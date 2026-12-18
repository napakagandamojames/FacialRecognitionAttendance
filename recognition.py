
import cv2
import json
import numpy as np

from pathlib import Path

# ----------------------------------
# CONFIGURATION
# ----------------------------------

DATASET_PATH = Path("dataset/student_faces")

MODEL_PATH = Path("trainer")
MODEL_FILE = MODEL_PATH / "face_model.yml"
LABELS_FILE = MODEL_PATH / "labels.json"


# ----------------------------------
# TRAIN LBPH RECOGNIZER
# ----------------------------------

def train_recognizer():

    print("\n===== LBPH FACE RECOGNITION TRAINING =====")

    # Check LBPH availability
    if not hasattr(cv2, "face"):
        print("Error: OpenCV face module unavailable.")
        return

    # Initialize LBPH recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    faces = []
    labels = []

    label_mapping = {}
    current_label = 0

    # Check dataset folder
    if not DATASET_PATH.exists():
        print("Error: Dataset folder not found.")
        return

    # Read student folders
    for student_folder in sorted(DATASET_PATH.iterdir()):

        if not student_folder.is_dir():
            continue

        student_id = student_folder.name

        print(f"\nLoading student: {student_id}")

        image_count = 0

        # Read facial images
        for image_path in sorted(student_folder.glob("*.jpg")):

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                print("Skipping invalid image:", image_path)
                continue

            # Standardize image size
            image = cv2.resize(image, (200, 200))

            faces.append(image)
            labels.append(current_label)

            image_count += 1

        if image_count > 0:

            label_mapping[str(current_label)] = student_id

            print("Images loaded:", image_count)

            current_label += 1

    # Validate dataset
    if len(faces) == 0:
        print("\nError: No valid images found.")
        return

    # Create trainer folder
    MODEL_PATH.mkdir(parents=True, exist_ok=True)

    print("\nTraining LBPH recognizer...")

    # Train model
    recognizer.train(
        faces,
        np.array(labels, dtype=np.int32)
    )

    # Save trained model
    recognizer.save(str(MODEL_FILE))

    # Save label mapping
    with open(LABELS_FILE, "w") as file:

        json.dump(
            label_mapping,
            file,
            indent=4
        )

    print("\n===== TRAINING COMPLETED =====")
    print("Total students:", current_label)
    print("Total images:", len(faces))
    print("Model saved:", MODEL_FILE)
    print("Labels saved:", LABELS_FILE)


# ----------------------------------
# MAIN PROGRAM
# ----------------------------------

if __name__ == "__main__":
    train_recognizer()
