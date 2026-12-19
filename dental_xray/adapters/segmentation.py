import base64
from io import BytesIO

import numpy as np
from PIL import Image


def png(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


class Segmenter:
    def __init__(self, spec, paths, device):
        import torch
        from torchvision.models import segmentation
        key = spec["id"]
        if key == "a2_u_net_resnet18":
            from .networks import UNetResNet18
            model = UNetResNet18()
            state = "model_state_dict"
        elif key == "a2_fcn_resnet50":
            from torchvision.models import resnet50
            from torchvision.ops.misc import FrozenBatchNorm2d
            from torchvision.models.segmentation.fcn import _fcn_resnet
            backbone = resnet50(weights=None, norm_layer=FrozenBatchNorm2d)
            model = _fcn_resnet(backbone, num_classes=1, aux=False)
            state = "best_model"
        else:
            model = segmentation.deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=1, aux_loss=False)
            state = "model"
        ck = torch.load(paths[0], map_location="cpu", weights_only=True)
        model.load_state_dict(ck[state])
        self.model = model.eval().requires_grad_(False).to(device)
        self.device = device

    def __call__(self,image):
        import torch
        from torchvision.transforms import functional as tf
        rgb = image.convert("RGB")
        x = tf.normalize(tf.to_tensor(rgb), [0.485,0.456,0.406], [0.229,0.224,0.225])
        with torch.inference_mode():
            logits = self.model(x.unsqueeze(0).to(self.device))
            if isinstance(logits,dict):
                logits = logits["out"]
            if logits.shape != (1,1,rgb.height,rgb.width):
                raise ValueError("Unexpected segmentation dimensions")
            probabilities = logits[0, 0].sigmoid().cpu().numpy()
            mask = probabilities >= 0.5
        lesion_pixels = int(mask.sum())
        mean_lesion_probability = (
            float(probabilities[mask].mean()) if lesion_pixels else None
        )
        overlay = np.array(rgb)
        overlay[mask] = (overlay[mask].astype(float)*0.5 + [127.5,0,0]).astype(np.uint8)
        return {"mask_png": png(Image.fromarray(mask.astype(np.uint8)*255)),
                "overlay_png": png(Image.fromarray(overlay)), "size": list(rgb.size),
                "lesion_pixels": lesion_pixels,
                "lesion_area_fraction": lesion_pixels / mask.size,
                "mean_lesion_probability": mean_lesion_probability,
                "peak_lesion_probability": float(probabilities.max()),
                "mask_threshold": 0.5}
