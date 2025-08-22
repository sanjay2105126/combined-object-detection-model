import torchvision
import torchvision.transforms as T
from PIL import Image
import torch
from .detector_base import Detector

class FasterRCNNDetector(Detector):
    def __init__(self):
        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
        self.model.eval()
        self.transform = T.ToTensor()
        self.labels = torchvision.models.detection.faster_rcnn.FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"]

    def detect(self, frame):
        img = Image.fromarray(frame)
        img_t = self.transform(img)
        with torch.no_grad():
            preds = self.model([img_t])[0]

        detections = []
        for i in range(len(preds["boxes"])):
            score = float(preds["scores"][i])
            if score < 0.05:
                continue
            box = preds["boxes"][i].tolist()
            label = self.labels[int(preds["labels"][i])]
            detections.append({
                "name": label,
                "confidence": round(score, 2),
                "box": {
                    "x1": int(box[0]),
                    "y1": int(box[1]),
                    "x2": int(box[2]),
                    "y2": int(box[3])
                }
            })
        return detections