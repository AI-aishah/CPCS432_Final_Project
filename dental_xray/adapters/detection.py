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
