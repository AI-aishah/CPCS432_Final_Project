"""Original FCOS / SSDLite centered letterbox and inverse coordinate transform."""
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.transforms.functional import resize, InterpolationMode


def letterbox_geometry(height, width, size):
    scale = size / max(height, width)
    new_height = max(1, round(height * scale))
    new_width = max(1, round(width * scale))
    top = (size - new_height) // 2
    left = (size - new_width) // 2
    return new_height, new_width, top, left


class LetterboxTransform(GeneralizedRCNNTransform):
    def __init__(self, original, size):
        self.size = size
        super().__init__(
            min_size=self.size, max_size=self.size,
            image_mean=original.image_mean, image_std=original.image_std,
            size_divisible=1,
        )

    def resize(self, image, target=None):
        height, width = image.shape[-2:]
        new_height, new_width, top, left = letterbox_geometry(height, width, self.size)
        resized = resize(image, [new_height, new_width], InterpolationMode.BILINEAR, antialias=True)

        # Torchvision normalizes before calling resize. Represent black in that same space.
        mean = image.new_tensor(self.image_mean)[:, None, None]
        std = image.new_tensor(self.image_std)[:, None, None]
        canvas = (-mean / std).expand(-1, self.size, self.size).clone()
        canvas[:, top:top + new_height, left:left + new_width] = resized

        if target is not None:
            boxes = target["boxes"]
            scale = boxes.new_tensor([new_width / width, new_height / height] * 2)
            offset = boxes.new_tensor([left, top] * 2)
            target["boxes"] = boxes * scale + offset
        return canvas, target

    def postprocess(self, result, image_shapes, original_image_sizes):
        if self.training:
            return result
        for detection, (height, width) in zip(result, original_image_sizes):
            new_height, new_width, top, left = letterbox_geometry(height, width, self.size)
            boxes = detection["boxes"]
            scale = boxes.new_tensor([new_width / width, new_height / height] * 2)
            offset = boxes.new_tensor([left, top] * 2)
            boxes = (boxes - offset) / scale
            boxes[:, 0::2].clamp_(0, width)
            boxes[:, 1::2].clamp_(0, height)
            keep = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
            detection["boxes"] = boxes[keep]
            detection["scores"] = detection["scores"][keep]
            detection["labels"] = detection["labels"][keep]
        return result
