"""Assignment 2 detector constructors and structured output conversion."""
import torch
from torch import nn
from torchvision.models.detection import (
    fcos_resnet50_fpn, retinanet_resnet50_fpn, ssdlite320_mobilenet_v3_large,
    FCOS_ResNet50_FPN_Weights, RetinaNet_ResNet50_FPN_Weights,
)
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.transforms.functional import resize, InterpolationMode

from .geometry import letterbox_geometry, LetterboxTransform

LABELS = {1: "PAI 3", 2: "PAI 4", 3: "PAI 5"}


def frozen_resnet50_fpn(size):
    from torchvision.models import resnet50
    from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
    from torchvision.models.detection.fcos import LastLevelP6P7
    from torchvision.ops.misc import FrozenBatchNorm2d
    backbone = resnet50(weights=None, norm_layer=FrozenBatchNorm2d)
    extra_blocks = LastLevelP6P7(256, 256)
    return _resnet_fpn_extractor(backbone, 3, returned_layers=[2, 3, 4], extra_blocks=extra_blocks)


def build_detector(model_id: str):
    if model_id == "a2_retinanet":
        model = retinanet_resnet50_fpn(weights=RetinaNet_ResNet50_FPN_Weights.COCO_V1,
                                       min_size=1024, max_size=1024, trainable_backbone_layers=3)
        head = model.head.classification_head
        layer = nn.Conv2d(head.cls_logits.in_channels, head.num_anchors * 3,
                          kernel_size=3, padding=1)
        layer.weight.data.normal_(0, .01)
        layer.bias.data.fill_(-torch.log(torch.tensor(99.)).item())
        head.cls_logits = layer
        head.num_classes = 3
        return model
    if model_id == "a2_ssdlite320":
        model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=4,
                                              trainable_backbone_layers=6, score_thresh=.001,
                                              detections_per_img=100, topk_candidates=400)
        model.transform = LetterboxTransform(model.transform, 320)
        return model
    if model_id == "a2_fcos":
        model = fcos_resnet50_fpn(weights=FCOS_ResNet50_FPN_Weights.COCO_V1,
                                  trainable_backbone_layers=3, score_thresh=.001,
                                  nms_thresh=.6, detections_per_img=100, topk_candidates=1000)
        model.transform = LetterboxTransform(model.transform, 640)
        return model
    raise ValueError(f"Unsupported detector: {model_id}")


def decode(model_id, prediction):
    labels = prediction["labels"].detach().cpu().tolist()
    if model_id == "a2_fcos":
        labels = [label + 1 for label in labels]
    elif model_id == "a2_yolov8n":
        labels = [label + 1 for label in labels]
    return [{"box_xyxy": [float(x) for x in box], "class": LABELS[int(label)],
             "confidence": float(score)}
            for box, label, score in zip(prediction["boxes"].detach().cpu().tolist(), labels,
                                         prediction["scores"].detach().cpu().tolist(), strict=True)]


class Detector:
    def __init__(self, model_id, checkpoint, device):
        self.model_id = model_id
        self.device = device
        if model_id == "a2_yolov8n":
            from ultralytics import YOLO
            self.model = YOLO(str(checkpoint))
            return
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if model_id == "a2_retinanet":
            model = retinanet_resnet50_fpn(weights=None, weights_backbone=None, num_classes=3,
                                           min_size=1024, max_size=1024, trainable_backbone_layers=3)
            model.backbone = frozen_resnet50_fpn(1024)
            head = model.head.classification_head
            head.cls_logits = nn.Conv2d(head.cls_logits.in_channels, head.num_anchors * 3, 3, padding=1)
            head.num_classes = 3
            model.load_state_dict(ck["best_model"], strict=True)
        elif model_id == "a2_ssdlite320":
            model = build_detector(model_id)
            model.load_state_dict(ck["model"], strict=True)
        elif model_id == "a2_fcos":
            model = fcos_resnet50_fpn(weights=None, weights_backbone=None, num_classes=3,
                                      trainable_backbone_layers=3, score_thresh=.001,
                                      nms_thresh=.6, detections_per_img=100, topk_candidates=1000)
            model.backbone = frozen_resnet50_fpn(640)
            head = model.head.classification_head
            old = head.cls_logits
            head.num_classes = 3
            head.cls_logits = nn.Conv2d(old.in_channels, head.num_anchors * 3,
                                         kernel_size=old.kernel_size, stride=old.stride,
                                         padding=old.padding)
            model.transform = LetterboxTransform(model.transform, 640)
            model.load_state_dict(ck["model"], strict=True)
        else:
            raise ValueError(f"Unknown detector {model_id}")
        self.model = model.eval().requires_grad_(False).to(device)

    def __call__(self, image):
        import numpy as np
        from PIL import Image
        if self.model_id == "a2_yolov8n":
            result = self.model.predict(np.asarray(image.convert("RGB")), imgsz=1024, verbose=False)[0]
            boxes = result.boxes
            return [{"box_xyxy": [float(v) for v in box.xyxy[0].cpu().tolist()],
                     "class": LABELS[int(box.cls.item()) + 1], "confidence": float(box.conf.item())}
                    for box in boxes]
        import torchvision.transforms.functional as tf
        rgb = image.convert("RGB")
        if self.model_id == "a2_retinanet":
            import cv2
            width, height = rgb.size
            scale = 1024 / max(width, height)
            nw, nh = max(1, round(width * scale)), max(1, round(height * scale))
            left, top = (1024 - nw) // 2, (1024 - nh) // 2
            resized = cv2.resize(np.asarray(rgb), (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((1024, 1024, 3), 114, dtype=np.uint8)
            canvas[top:top + nh, left:left + nw] = resized
            x = tf.to_tensor(Image.fromarray(canvas)).to(self.device)
            with torch.inference_mode():
                pred = self.model([x])[0]
            # torchvision may return inference tensors; clone before applying
            # the inverse letterbox transform in place.
            b = pred["boxes"].clone()
            b[:, [0, 2]] = ((b[:, [0, 2]] - left) / nw * width).clamp(0, width)
            b[:, [1, 3]] = ((b[:, [1, 3]] - top) / nh * height).clamp(0, height)
            pred["boxes"] = b
            pred["labels"] = pred["labels"] + 1
            return decode(self.model_id, pred)
        x = tf.to_tensor(rgb).to(self.device)
        with torch.inference_mode():
            pred = self.model([x])[0]
        return decode(self.model_id, pred)
