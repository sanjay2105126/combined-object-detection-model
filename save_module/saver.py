import os
import json
from datetime import datetime

class Saver:
    def __init__(self, output_dir="json"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def save(self, camera_name, detections):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.output_dir, f"{camera_name}_{timestamp}.json")
        record = {
            "timestamp": datetime.now().isoformat(),
            "camera": camera_name,
            "detections": detections
        }
        with open(filename, "w") as f:
            json.dump(record, f, indent=4)
        print(f"[Saver] Saved detections from {camera_name} to {filename}")