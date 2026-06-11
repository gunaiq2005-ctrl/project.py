import cv2

# Uses OpenCV's built-in background subtraction — NO mediapipe needed!
# Detects hand-like motion regions via frame differencing.

class HandDetector:
    def __init__(self, sensitivity=25):
        self.sensitivity = sensitivity
        self.prev_gray = None
        self.hand_positions = []  # list of (cx, cy) per detected region

    def find_hands(self, img, draw=True):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        self.hand_positions = []

        if self.prev_gray is None:
            self.prev_gray = gray
            return img

        # Frame difference to detect motion
        diff = cv2.absdiff(self.prev_gray, gray)
        _, thresh = cv2.threshold(diff, self.sensitivity, 255, cv2.THRESH_BINARY)
        dilated = cv2.dilate(thresh, None, iterations=3)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Filter by size to get hand-like blobs
        valid = [c for c in contours if cv2.contourArea(c) > 3000]
        # Take up to 2 largest
        valid = sorted(valid, key=cv2.contourArea, reverse=True)[:2]

        for c in valid:
            x, y, w, h = cv2.boundingRect(c)
            cx = x + w // 2
            cy = y + h // 2
            self.hand_positions.append((cx, cy))
            if draw:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(img, (cx, cy), 5, (0, 0, 255), -1)

        self.prev_gray = gray
        return img

    def get_positions(self):
        return self.hand_positions  # list of (cx, cy)
