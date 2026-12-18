
import cv2
import sqlite3
import json

from pathlib import Path
from datetime import datetime, date

# ----------------------------------
# CONFIGURATION
# ----------------------------------

DATABASE = "attendance.db"

MODEL_FILE = Path("trainer/face_model.yml")
LABELS_FILE = Path("trainer/labels.json")

CASCADE_PATH = (
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Adjust after testing with enrolled and unknown faces
CONFIDENCE_THRESHOLD = 70


# ----------------------------------
# LOAD FACE DETECTOR
# ----------------------------------

face_detector = cv2.CascadeClassifier(CASCADE_PATH)

if face_detector.empty():
    print("Error: Face detector could not load.")
    raise SystemExit


# ----------------------------------
# LOAD TRAINED MODEL
# ----------------------------------

if not MODEL_FILE.exists() or not LABELS_FILE.exists():
    print("Error: Trained model files not found.")
    print("Run recognition.py first.")
    raise SystemExit

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(str(MODEL_FILE))

with open(LABELS_FILE, "r") as file:
    labels = json.load(file)


# ----------------------------------
# DATABASE FUNCTIONS
# ----------------------------------

def get_student(student_id):

    connection = sqlite3.connect(DATABASE)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT full_name
        FROM students
        WHERE student_id = ?
    """, (student_id,))

    result = cursor.fetchone()
    connection.close()

    return result[0] if result else None


def mark_attendance(student_id):

    connection = sqlite3.connect(DATABASE)
    cursor = connection.cursor()

    today = date.today().isoformat()
    timestamp = datetime.now().isoformat(timespec="seconds")

    # Check if already recorded today
    cursor.execute("""
        SELECT id
        FROM attendance
        WHERE student_id = ?
        AND attendance_date = ?
    """, (student_id, today))

    existing = cursor.fetchone()

    if existing:
        connection.close()
        return False

    cursor.execute("""
        INSERT INTO attendance
        (student_id, attendance_date, timestamp)
        VALUES (?, ?, ?)
    """, (student_id, today, timestamp))

    connection.commit()
    connection.close()

    return True


# ----------------------------------
# REAL-TIME FACE RECOGNITION
# ----------------------------------

def start_recognition():

    print("\n===== REAL-TIME FACE RECOGNITION =====")

    camera = cv2.VideoCapture(0, cv2.CAP_MSMF)

    if not camera.isOpened():
        print("Error: Cannot access DroidCam.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("DroidCam connected!")
    print("Press Q to exit.")

    while True:

        success, frame = camera.read()

        if not success:
            print("Cannot read camera frame.")
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(80, 80)
        )

        for (x, y, w, h) in faces:

            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            label, confidence = recognizer.predict(face)

            if (
                str(label) in labels
                and confidence < CONFIDENCE_THRESHOLD
            ):

                student_id = labels[str(label)]
                full_name = get_student(student_id)

                if full_name:

                    marked = mark_attendance(student_id)

                    if marked:
                        status = "Attendance Recorded"
                        print(
                            f"{student_id} - {full_name}: "
                            "Attendance recorded."
                        )
                    else:
                        status = "Already Recorded"

                    display_name = full_name

                    color = (0, 255, 0)

                else:
                    display_name = "Student Not Found"
                    status = "Unknown"
                    color = (0, 0, 255)

            else:
                display_name = "Unknown Face"
                status = "Not Registered"
                color = (0, 0, 255)

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            cv2.putText(
                frame,
                display_name,
                (x, y-30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            cv2.putText(
                frame,
                status,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        cv2.imshow("Student Attendance System", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


# ----------------------------------
# MAIN PROGRAM
# ----------------------------------

if __name__ == "__main__":
    start_recognition()
