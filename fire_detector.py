import cv2
import numpy as np

class FireDetector:
    def detect_fire(self, frame):
        # Noise reduction
        blurred = cv2.GaussianBlur(frame, (7, 7), 0)

        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Strict fire HSV range
        lower_fire = np.array([18, 150, 150])
        upper_fire = np.array([35, 255, 255])

        mask = cv2.inRange(hsv, lower_fire, upper_fire)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            area = cv2.contourArea(contour)

            # Higher area threshold for 1080p
            if area > 5000:
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(frame, (x, y), (x + w, y + h),
                              (0, 0, 255), 2)
                cv2.putText(frame, "FIRE DETECTED",
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255), 2)

        return frame
