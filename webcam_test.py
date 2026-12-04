
import cv2
import time

print("Testing webcam with MJPG format...")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera could not open!")
    exit()

# Try MJPG video format
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

time.sleep(2)

print("Resolution:", cap.get(cv2.CAP_PROP_FRAME_WIDTH),
      "x", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

while True:
    ret, frame = cap.read()

    if not ret:
        print("Frame capture failed")
        break

    print("Brightness:", round(frame.mean(), 2))

    cv2.imshow("SignSpeak AI - MJPG Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
