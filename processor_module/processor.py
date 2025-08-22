import cv2
from prefect import flow, task
from typing import Dict, Any
from config import CONFIG
from capture_module.capture import Camera
from detection_module.detector_yolo import YOLODetector
from detection_module.detector_faster import FasterRCNNDetector
from save_module.saver import Saver

@task
def capture_frame(cameras: Dict[str, Camera]) -> Dict[str, Any]:
    frames = {}
    for cam_name, cam in cameras.items():
        if cam.open():  # Only proceed if camera opens successfully
            frame = cam.read()
            if frame is not None:
                frames[cam_name] = frame
    return frames

@task
def detect_objects(frames: Dict[str, Any], detector) -> Dict[str, Any]:
    detections = {}
    for cam_name, frame in frames.items():
        detections[cam_name] = detector.detect(frame)
    return detections

@task
def save_results(detections: Dict[str, Any], saver: Saver):
    for cam_name, det in detections.items():
        saver.save(cam_name, det)

@flow(name="CameraProcessingFlow")
def processing_flow(detector_type: str = CONFIG.DETECTOR_TYPE, show: bool = True):
    detector = YOLODetector() if detector_type == "yolo" else FasterRCNNDetector()
    saver = Saver(CONFIG.OUTPUT_DIR)
    cameras = {name: Camera(url, name) for name, url in CONFIG.CAMERAS.items()}

    print("[Flow] Starting pipeline. Press 'q' to quit.")
    while True:
        frames = capture_frame(cameras)
        if not frames:  # If no frames captured, skip processing
            print("[Flow] No active cameras, sleeping for 1 second...")
            import time; time.sleep(1)
            continue
        detections = detect_objects(frames, detector)
        save_results(detections, saver)

        if show:
            for cam_name, frame in frames.items():
                cv2.imshow(cam_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    # Cleanup
    for cam in cameras.values():
        cam.release()
    cv2.destroyAllWindows()
    print("[Flow] Pipeline completed.")