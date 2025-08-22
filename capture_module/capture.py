import cv2

class Camera:
    def __init__(self, source, name="Camera"):
        self.source = source
        self.name = name
        self.cap = None

    def open(self):
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            print(f"[Capture] Failed to open {self.name}: {self.source}")
            return False
        print(f"[Capture] {self.name} opened ✅")
        return True

    def read(self):
        if not self.cap or not self.cap.isOpened():
            return None
        ret, frame = self.cap.read()
        return frame if ret else None

    def release(self):
        if self.cap and self.cap.isOpened():
            self.cap.release()
            print(f"[Capture] {self.name} released")