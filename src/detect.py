"""Object detection: which objects are in an image, and where?

    from src.detect import Detector
    for found in Detector().detect(Image.open("lunch.jpg")):
        print(found["label"], found["score"], found["box"])

Uses Faster R-CNN (Ren et al., NeurIPS 2015) with a ResNet-50, trained by torchvision on the 80 classes of COCO.
"""
import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.transforms.functional import to_tensor

from .data import DATA_DIR

WEIGHTS = DATA_DIR / "detector/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
LABELS = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1.meta["categories"]


class Detector:
    def __init__(self, device=None, weights=WEIGHTS):
        if not weights.exists():
            raise FileNotFoundError(f"{weights} is missing: run scripts/get_data.sh")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def detect(self, image, threshold=0.5):
        """Objects in a PIL image: label, score and box (left, top, right, bottom) as parts of the width and height."""
        image = image.convert("RGB")
        found = self.model([to_tensor(image).to(self.device)])[0]
        size = torch.tensor([image.width, image.height] * 2)
        return [dict(label=LABELS[int(label)], score=round(float(score), 3),
                     box=[round(v, 4) for v in (box / size).tolist()])
                for box, label, score in zip(found["boxes"].cpu(), found["labels"], found["scores"]) if score >= threshold]
