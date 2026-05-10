import cv2

def draw_title(frame, text):
    cv2.putText(
        frame,
        text,
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2
    )
