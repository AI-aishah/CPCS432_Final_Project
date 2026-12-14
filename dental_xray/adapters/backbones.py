"""Final CNN preprocessing and native head-hook extraction from final_cnn_loaders.py."""
import torch
from torchvision import models
from torchvision.transforms import functional as TF, InterpolationMode

M, R, E = "MobileNetV2", "ResNet50", "EfficientNet-B0"
WIDTH = {M: 1280, R: 2048, E: 1280}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def preprocess(name, image):
    """Follow the per-backbone grayscale order and original centered letterbox."""
    require(name in WIDTH, 'Unknown CNN')
    if name == R:
        image = TF.rgb_to_grayscale(image.convert('RGB'), num_output_channels=3)
    else:
        image = image.convert('L')
        if name == M:
            image = TF.rgb_to_grayscale(image, num_output_channels=3)
    scale = 224 / max(image.size)
    w, h = (max(1, min(224, round(v * scale))) for v in image.size)
    image = TF.resize(image, [h,w], InterpolationMode.BILINEAR, antialias=True)
    x, y = (224-w)//2, (224-h)//2
    image = TF.pad(image, [x,y,224-w-x,224-h-y], fill=0)
    if name == E:
        image = TF.rgb_to_grayscale(image, num_output_channels=3)
    return TF.normalize(TF.to_tensor(image), [0.485,0.456,0.406], [0.229,0.224,0.225])


@torch.inference_mode()
def predict(model, batch):
    """Single native forward. Return pooled features, original logits and T=1 probabilities."""
    require(not any(m.training for m in model.modules()) and
            not any(p.requires_grad for p in model.parameters()), 'Model must be frozen in eval mode')
    require(batch.ndim==4 and batch.shape[1:]==(3,224,224) and batch.shape[0]>0
            and batch.dtype==torch.float32 and torch.isfinite(batch).all(), 'Invalid input')
    head = model.fc if isinstance(model, models.ResNet) else model.classifier
    captured = []
    hook = head.register_forward_pre_hook(lambda mod, args: captured.append(args[0].detach()))
    try:
        logits = model(batch.to(next(model.parameters()).device))
    finally:
        hook.remove()
    require(len(captured)==1 and logits.shape==(len(batch),3), 'Unexpected native forward')
    pooled = captured[0]
    probs = logits.softmax(dim=1)
    require(all(torch.isfinite(t).all() for t in (pooled,logits,probs)), 'Nonfinite forward')
    require((probs>=0).all() and (probs<=1).all() and
            torch.allclose(probs.sum(1),torch.ones_like(probs[:,0]),rtol=0,atol=1e-6),'Invalid softmax')
    return pooled, logits, probs
