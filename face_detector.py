import cv2

class FaceDetector:
    def __init__(self, cascade_path):
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.last_faces = []
        self.missed_frames = 0

    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Blur ONLY grayscale for stable detection
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=6,
            minSize=(120, 120)  # tuned for 1080p
        )

        if len(faces) > 0:
            self.last_faces = faces
            self.missed_frames = 0
        else:
            self.missed_frames += 1

        if self.missed_frames < 5:
            for (x, y, w, h) in self.last_faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h),
                              (0, 255, 0), 2)
                cv2.putText(frame, "Face",
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0), 2)

        return frame
