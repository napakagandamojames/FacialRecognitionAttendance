
import cv2

backends = [
    ("Default", cv2.CAP_ANY),
    ("MSMF", cv2.CAP_MSMF),
    ("DSHOW", cv2.CAP_DSHOW)
]

for name, backend in backends:

    print(f"\nTesting {name} backend...")

    camera = cv2.VideoCapture(1, backend)

    if camera.isOpened():
        print(f"{name}: Camera opened!")

        success, frame = camera.read()

        if success:
            print("Frame received successfully!")

            cv2.imshow(name, frame)
            cv2.waitKey(3000)
            cv2.destroyAllWindows()
        else:
            print("Camera opened but no frame received.")

    else:
        print(f"{name}: Cannot access camera.")

    camera.release()

print("\nTesting completed!")
