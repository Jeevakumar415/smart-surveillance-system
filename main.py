import cv2
from face_detector import FaceDetector
from fire_detector import FireDetector
from utils import draw_title

# Initialize detectors
face_detector = FaceDetector("haarcascade_frontalface_default.xml")
fire_detector = FireDetector()

# Open webcam
cap = cv2.VideoCapture(0)

# FORCE FULL HD QUALITY
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

# Check actual resolution
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Camera Resolution: {width} x {height}")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = face_detector.detect_faces(frame)
    frame = fire_detector.detect_fire(frame)

    draw_title(frame, "Smart Surveillance System - Full HD")

    cv2.imshow("Smart Surveillance", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
