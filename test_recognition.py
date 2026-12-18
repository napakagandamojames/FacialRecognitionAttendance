
import cv2

print("OpenCV Version:", cv2.__version__)

# Check if the face module exists
if hasattr(cv2, "face"):
    print("SUCCESS: OpenCV Face Module is available!")

    # Check if LBPH is available
    if hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        print("SUCCESS: LBPH Face Recognition is available!")
    else:
        print("LBPH recognizer is not available.")

else:
    print("ERROR: OpenCV Face Module is missing.")
