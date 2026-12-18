
import cv2

for index in range(5):

    print(f"\nTesting camera {index}")

    camera = cv2.VideoCapture(index, cv2.CAP_MSMF)

    if not camera.isOpened():
        print("Unavailable")
        camera.release()
        continue

    print("Camera opened!")

    for attempt in range(10):
        success, frame = camera.read()

        if success and frame is not None:
            print("Frame received:", frame.shape)

            cv2.imshow("DroidCam OpenCV Test", frame)
            cv2.waitKey(2000)
            break

    camera.release()
    cv2.destroyAllWindows()

print("\nTesting completed.")
