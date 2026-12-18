
import cv2
import os
import re
import sqlite3

from pathlib import Path
from datetime import datetime

# ----------------------------------
# CONFIGURATION
# ----------------------------------

DATASET_PATH = Path("dataset/student_faces")
DATABASE = "attendance.db"

TOTAL_IMAGES = 30

# OpenCV's built-in face detector
FACE_CASCADE_PATH = (
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

FACE_CASCADE = cv2.CascadeClassifier(
    FACE_CASCADE_PATH
)

if FACE_CASCADE.empty():
    print("ERROR: Face detection model could not be loaded.")
    print("Model path:", FACE_CASCADE_PATH)
else:
    print("Face detection model loaded successfully!")


# ----------------------------------
# STUDENT REGISTRATION
# ----------------------------------

def register_student():

    print("\n===== STUDENT REGISTRATION =====")

    student_id = input("Enter Student ID: ").strip()
    full_name = input("Enter Full Name: ").strip()

    # Validate inputs
    if not student_id or not full_name:
        print("Error: All fields are required.")
        return

    # Restrict folder names to safe characters
    if not re.fullmatch(r"[A-Za-z0-9_-]+", student_id):
        print("Error: Student ID can only contain letters, numbers,")
        print("underscores, and hyphens.")
        return

    if FACE_CASCADE.empty():
        print("Error: Face detection model could not be loaded.")
        print("Model path:", FACE_CASCADE_PATH)
        return


    # ----------------------------------
    # CHECK DATABASE
    # ----------------------------------

    connection = sqlite3.connect(DATABASE)
    cursor = connection.cursor()

    cursor.execute(
        "SELECT student_id FROM students WHERE student_id = ?",
        (student_id,)
    )

    existing_student = cursor.fetchone()
    connection.close()

    if existing_student:
        print("Error: Student ID already registered.")
        return

    # ----------------------------------
    # CREATE STUDENT FOLDER
    # ----------------------------------

    student_folder = DATASET_PATH / student_id

    if student_folder.exists():
        print("Error: A dataset folder already exists for this ID.")
        print("Please check the existing registration first.")
        return

    student_folder.mkdir(parents=True, exist_ok=False)

    # ----------------------------------
    # OPEN WEBCAM
    # ----------------------------------


    # OPEN DROIDCAM
    camera = cv2.VideoCapture(0, cv2.CAP_MSMF)

    if not camera.isOpened():
        print("Error: Cannot access DroidCam.")
        student_folder.rmdir()
        return

    # Set camera resolution
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\nDroidCam connected successfully!")


    print("\nCamera opened successfully!")
    print("Position your face in front of the camera.")
    print("Press SPACE to capture an image.")
    print("Press Q to cancel registration.")

    image_count = 0

    try:
        while image_count < TOTAL_IMAGES:

            success, frame = camera.read()

            if not success:
                print("Cannot read camera frame.")
                break

            # Convert image to grayscale
            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            # Detect faces
            faces = FACE_CASCADE.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(80, 80)
            )

            # Draw rectangles around detected faces
            for (x, y, w, h) in faces:
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

            # Display instructions
            cv2.putText(
                frame,
                f"Images: {image_count}/{TOTAL_IMAGES}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "SPACE = Capture | Q = Cancel",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow("Student Face Registration", frame)

            key = cv2.waitKey(1) & 0xFF

            # Cancel registration
            if key == ord("q"):
                print("Registration cancelled.")
                break

            # Capture image when SPACE is pressed
            if key == 32:

                # Only accept exactly one detected face
                if len(faces) != 1:
                    print("Please make sure only one face is visible.")
                    continue

                x, y, w, h = faces[0]

                # Crop face
                face = gray[y:y+h, x:x+w]

                # Standardize face dimensions
                face = cv2.resize(face, (200, 200))

                image_count += 1

                image_name = (
                    f"{student_id}_{image_count:03d}.jpg"
                )

                image_path = student_folder / image_name

                cv2.imwrite(str(image_path), face)

                print(
                    f"Captured image {image_count}/{TOTAL_IMAGES}"
                )

    finally:
        camera.release()
        cv2.destroyAllWindows()

    # ----------------------------------
    # SAVE STUDENT INFORMATION
    # ----------------------------------

    if image_count == TOTAL_IMAGES:

        connection = sqlite3.connect(DATABASE)
        cursor = connection.cursor()

        try:
            cursor.execute("""
                INSERT INTO students
                (student_id, full_name, created_at)
                VALUES (?, ?, ?)
            """, (
                student_id,
                full_name,
                datetime.now().isoformat(timespec="seconds")
            ))

            connection.commit()

            print("\nRegistration successful!")
            print("Student ID:", student_id)
            print("Student Name:", full_name)
            print("Images captured:", image_count)

        except sqlite3.Error as error:
            print("Database error:", error)

        finally:
            connection.close()

    else:
        # Remove incomplete facial data
        for image in student_folder.glob("*.jpg"):
            image.unlink()

        student_folder.rmdir()

        print("\nRegistration incomplete.")
        print("No student record was saved.")


# ----------------------------------
# MAIN PROGRAM
# ----------------------------------

if __name__ == "__main__":
    register_student()
