"""Original Assignment 1 feature calculations adapted to in-memory grayscale crops."""
from __future__ import annotations
import cv2
import numpy as np
from skimage.feature import local_binary_pattern, hog
from skimage.filters import gabor
from PIL import Image

P, R, METHOD, N_BINS = 8, 1, "uniform", 10
LBP_POINTS, LBP_RADIUS, LBP_METHOD, LBP_BINS = P, R, METHOD, N_BINS
LBP_GRID = (4,4)
ORB_GRID = 2
VOCABULARY_SIZE = DESCRIPTOR_BYTES = 32
orientations = [0, np.pi/4, np.pi/2, 3*np.pi/4]
frequencies = [0.1, 0.2]
ORB_SETTINGS = {
    "nfeatures": 500,
    "scaleFactor": 1.2,
    "nlevels": 8,
    "edgeThreshold": 31,
    "firstLevel": 0,
    "WTA_K": 2,
    "patchSize": 31,
    "fastThreshold": 20,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def lbp_histogram(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Uniform P=8, R=1 LBP and its exact 10-bin L1 histogram."""

    pattern = local_binary_pattern(pixels, P=P, R=R, method=METHOD)
    counts, _ = np.histogram(pattern.ravel(), bins=np.arange(N_BINS + 1))
    require(int(counts.sum()) == pixels.size, "LBP histogram lost pixels.")
    return pattern, counts.astype(np.float32) / float(pixels.size)


def make_orb() -> cv2.ORB:
    orb = cv2.ORB_create(
        **ORB_SETTINGS,
        scoreType=cv2.ORB_HARRIS_SCORE,
    )
    require(orb.descriptorSize() == DESCRIPTOR_BYTES, "Unexpected ORB descriptor size.")
    return orb


def describe(image: np.ndarray, orb: cv2.ORB) -> tuple[list[Any], np.ndarray]:
    keypoints, descriptors = orb.detectAndCompute(image, None)
    keypoints = list(keypoints) if keypoints is not None else []
    descriptors = np.empty((0, DESCRIPTOR_BYTES), dtype=np.uint8) if descriptors is None else descriptors
    require(
        descriptors.dtype == np.uint8 and descriptors.ndim == 2 and descriptors.shape[1] == DESCRIPTOR_BYTES,
        "Unexpected ORB descriptor array.",
    )
    require(len(keypoints) == len(descriptors), "ORB keypoint/descriptor mismatch.")
    return keypoints, descriptors


def assign_words(descriptors: np.ndarray, vocabulary: np.ndarray) -> np.ndarray:
    require(len(descriptors) > 0, "Cannot assign an empty descriptor set.")
    require(vocabulary.shape == (VOCABULARY_SIZE, DESCRIPTOR_BYTES), "Invalid vocabulary shape.")
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False).match(descriptors, vocabulary)
    require(len(matches) == len(descriptors), "Hamming assignment did not cover every descriptor.")
    assignments = np.empty(len(descriptors), dtype=np.int32)
    for match in matches:
        assignments[match.queryIdx] = match.trainIdx
    require(((assignments >= 0) & (assignments < VOCABULARY_SIZE)).all(), "Invalid visual-word assignment.")
    return assignments


def spatial_lbp(image, original_size):
    lbp = local_binary_pattern(
        image, LBP_POINTS, LBP_RADIUS, LBP_METHOD
    )

    # Recover the valid image region (exclude gray padding)
    w, h = original_size
    scale = min(image.shape[1] / w, image.shape[0] / h)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    x0 = (image.shape[1] - new_w) // 2
    y0 = (image.shape[0] - new_h) // 2

    mask = np.zeros(image.shape, dtype=bool)
    mask[y0:y0 + new_h, x0:x0 + new_w] = True

    # Exclude the boundary where LBP neighbors touch padding
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False

    # Extract normalized histograms from a 4x4 grid
    features = []

    for row_idx in range(LBP_GRID[0]):
        for col_idx in range(LBP_GRID[1]):

            y1 = row_idx * image.shape[0] // LBP_GRID[0]
            y2 = (row_idx + 1) * image.shape[0] // LBP_GRID[0]
            x1 = col_idx * image.shape[1] // LBP_GRID[1]
            x2 = (col_idx + 1) * image.shape[1] // LBP_GRID[1]

            values = lbp[y1:y2, x1:x2][mask[y1:y2, x1:x2]]

            hist, _ = np.histogram(
                values,
                bins=np.arange(LBP_BINS + 1)
            )

            hist = hist.astype(np.float32)
            hist /= hist.sum() + 1e-8

            features.extend(hist)

    return np.asarray(features, dtype=np.float32)


def regional_orb(image, original_size):
    orb = cv2.ORB_create(nfeatures=200, fastThreshold=10)
    height, width = image.shape

    # Identify the non-padding region
    scale = min(width / original_size[0], height / original_size[1])
    valid_w = min(width, round(original_size[0] * scale))
    valid_h = min(height, round(original_size[1] * scale))

    x0 = (width - valid_w) // 2
    y0 = (height - valid_h) // 2

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y0 + valid_h, x0:x0 + valid_w] = 255

    # Keep keypoints away from artificial padding boundaries
    mask = cv2.erode(mask, np.ones((31, 31), np.uint8))

    # Detect keypoints and descriptors
    keypoints, descriptors = orb.detectAndCompute(image, mask)

    features = np.zeros(
        (ORB_GRID, ORB_GRID, 256),
        dtype=np.float32
    )

    if descriptors is None:
        return features.ravel(), 0

    # Convert 32-byte ORB descriptors into 256 binary values
    bits = np.unpackbits(descriptors, axis=1)

    # Aggregate descriptors by spatial region
    for r in range(ORB_GRID):
        for c in range(ORB_GRID):
            indices = [
                i for i, kp in enumerate(keypoints)
                if (
                    int(kp.pt[1] * ORB_GRID / height) == r
                    and int(kp.pt[0] * ORB_GRID / width) == c
                )
            ]

            if indices:
                features[r, c] = bits[indices].mean(axis=0)

    return features.ravel(), len(keypoints)


def preprocess_gray_padding(image):
    target_w, target_h = 160, 256

    h, w = image.shape
    scale = min(target_w / w, target_h / h)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_LANCZOS4
    )

    canvas = np.full(
        (target_h, target_w), 128, dtype=np.uint8
    )

    x = (target_w - new_w) // 2
    y = (target_h - new_h) // 2

    canvas[y:y+new_h, x:x+new_w] = resized

    return canvas.astype(np.float32) / 255.0


def extract_gabor_features(image):

    # Image must already be preprocessed
    features = []

    for frequency in frequencies:
        for theta in orientations:

            real, imag = gabor(
                image,
                frequency=frequency,
                theta=theta
            )

            # Magnitude of the filter response
            magnitude = np.hypot(real, imag)

            # Two statistical features per filter
            features.append(np.mean(magnitude))
            features.append(np.std(magnitude))

    return np.array(features, dtype=np.float32)
