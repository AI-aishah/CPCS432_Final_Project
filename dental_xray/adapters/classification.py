"""Assignment 1 feature pipelines and final HANOI classifier adapters."""
import numpy as np
from PIL import Image


def named(labels, scores):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(labels),) or not np.isfinite(scores).all():
        raise ValueError("Unexpected score shape or nonfinite classifier output")
    return dict(zip(labels, scores.tolist(), strict=True))


def tooth_pixels(image, dataset):
    if dataset == "dentex3":
        from .features import preprocess_gray_padding
        return preprocess_gray_padding(np.asarray(image.convert("L")))
    crop = image.convert("L")
    crop.thumbnail((160, 256), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (160, 256), 128)
    canvas.paste(crop, ((160-crop.width)//2, (256-crop.height)//2))
    return np.asarray(canvas)


def features(image, spec, vocab):
    from . import features as f
    key = spec["id"].split("_")[2]
    dataset = spec["dataset"]
    if dataset == "hanoi":
        pixels = np.asarray(image.convert("L"))
        if key == "lbp":
            return f.lbp_histogram(pixels)[1]
        _, descriptors = f.describe(pixels, f.make_orb())
        if not len(descriptors):
            return np.zeros(32, dtype=np.float32)
        counts = np.bincount(f.assign_words(descriptors, vocab), minlength=32)
        return counts.astype(np.float32) / len(descriptors)
    pixels = tooth_pixels(image, dataset)
    if key == "lbp":
        return f.spatial_lbp(pixels, image.size)
    if key == "orb":
        return f.regional_orb(pixels, image.size)[0]
    if key == "hog":
        return f.hog(pixels, orientations=9, pixels_per_cell=(8,8),
                     cells_per_block=(2,2), block_norm="L2-Hys").astype(np.float32)
    return f.extract_gabor_features(pixels)


class AssignmentOne:
    def __init__(self, spec, paths, device):
        import joblib
        self.spec = spec
        self.device = device
        self.scaler = self.vocab = None
        path = paths[0]
        if path.suffix == ".pt":
            import torch
            from .networks import SmallLesionCNN
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if ck["class_to_index"] != dict(zip(spec["classes"], range(3))):
                raise ValueError("Unexpected checkpoint label mapping")
            self.model = SmallLesionCNN(ck["architecture"]["dropout_probability"])
            self.model.load_state_dict(ck["model_state_dict"])
            self.model.eval().requires_grad_(False).to(device)
        elif path.suffix == ".keras":
            import tensorflow as tf
            self.tf_device = "/CPU:0" if device == "cpu" or not tf.config.list_physical_devices("GPU") else "/GPU:0"
            with tf.device(self.tf_device):
                self.model = tf.keras.models.load_model(path, compile=False)
        else:
            self.model = joblib.load(path)
            if isinstance(self.model, dict):
                self.scaler = self.model["scaler"]
                self.model = self.model["model"]
        if len(paths) > 1 and paths[1].suffix == ".npz":
            with np.load(paths[1], allow_pickle=False) as data:
                self.vocab = data["vocabulary"]
        elif len(paths) > 1 and self.scaler is None:
            support = joblib.load(paths[1])
            self.scaler = support["scaler"] if isinstance(support, dict) else support

    def __call__(self, image):
        labels = self.spec["classes"]
        dataset = self.spec["dataset"]
        key = self.spec["id"]
        if "_cnn_" in key and dataset == "hanoi":
            import torch
            pixels = image.convert("L").resize((128,128), Image.Resampling.BILINEAR)
            batch = torch.tensor(np.array(pixels), device=self.device).float()[None,None] / 255
            with torch.inference_mode():
                probs = self.model(batch).softmax(1)[0].cpu().numpy()
            return {"label": labels[probs.argmax()], "probabilities": named(labels, probs)}
        if "_cnn_" in key:
            x = tooth_pixels(image, dataset)
            if dataset == "dentex4":
                x = x.astype(np.float32) / 255
            x = x[None,:,:,None]
        else:
            x = features(image, self.spec, self.vocab)[None,:]
            if self.scaler is not None:
                x = self.scaler.transform(x)
        if hasattr(self, "tf_device"):
            import tensorflow as tf
            with tf.device(self.tf_device):
                probs = self.model(x, training=False).numpy()[0]
            return {"labels": [l for l,p in zip(labels,probs,strict=True) if p >= 0.5],
                    "probabilities": named(labels, probs)}
        # Some source Joblib pipelines were serialized by scikit-learn 1.9.1.
        # scikit-learn 1.6.1's Pipeline fitted-state check rejects their valid
        # fitted child estimators. Apply the saved fitted steps directly; this
        # uses the original scaler/classifier parameters without changing them.
        estimator = self.model
        if hasattr(self.model, "steps"):
            for _, step in self.model.steps[:-1]:
                x = step.transform(x)
            estimator = self.model.steps[-1][1]
        pred = estimator.predict(x)[0]
        if dataset == "hanoi":
            if list(self.model.classes_) != labels:
                raise ValueError("Estimator class order mismatch")
            result = {"label": str(pred)}
        else:
            result = {"labels": [l for l,v in zip(labels,pred,strict=True) if v]}
        if hasattr(estimator, "predict_proba"):
            try:
                raw = estimator.predict_proba(x)
            except Exception as exc:
                # Saved HANOI SVC models have probability=False. Their native
                # output is a decision margin, never a calibrated probability.
                from sklearn.exceptions import NotFittedError
                if not isinstance(exc, NotFittedError) or "probability=False" not in str(exc):
                    raise
                raw = None
            if raw is not None:
                if isinstance(raw, list):
                    probs = [p[0, list(c).index(1)] if 1 in c else 0
                             for p,c in zip(raw,estimator.classes_,strict=True)]
                else:
                    probs = raw[0]
                result["probabilities"] = named(labels, probs)
            elif hasattr(estimator, "decision_function"):
                result["decision_scores"] = named(labels, estimator.decision_function(x)[0])
        elif hasattr(estimator, "decision_function"):
            result["decision_scores"] = named(labels, estimator.decision_function(x)[0])
        elif hasattr(self.model, "estimators_"):
            result["decision_scores"] = named(labels, [m.decision_function(x)[0] for m in self.model.estimators_])
        return result


class FinalCNN:
    def __init__(self, spec, paths, device):
        import torch
        from torchvision import models
        from torch import nn
        self.name = spec["name"].split(" — ")[0]
        self.device = device
        ck = torch.load(paths[0], map_location="cpu", weights_only=True)
        if self.name == "ResNet50":
            model = models.resnet50(weights=None)
            model.load_state_dict(torch.load(paths[1], map_location="cpu", weights_only=True))
            model.fc = nn.Linear(2048,3)
            model.fc.load_state_dict(ck["head"])
            model.layer4[-1].load_state_dict(ck["last_unit"])
        else:
            if self.name == "MobileNetV2":
                model = models.mobilenet_v2(weights=None)
                model.classifier = nn.Sequential(nn.Linear(1280,3))
            else:
                model = models.efficientnet_b0(weights=None)
                model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280,3))
            model.load_state_dict(ck["model_state_dict"])
        self.model = model.eval().requires_grad_(False).to(device)

    def extract(self, image):
        from .backbones import preprocess, predict
        batch = preprocess(self.name, image).unsqueeze(0)
        pooled, logits, _ = predict(self.model, batch)
        # The locked final evaluation serializes a float64 softmax of native logits.
        values = logits[0].cpu().double().numpy()
        exp = np.exp(values - values.max())
        return pooled.cpu(), exp / exp.sum()
