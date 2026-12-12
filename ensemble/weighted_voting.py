"""Probability fusion only; no model loading or training."""
import numpy as np

def weighted_vote(probabilities, weights=None):
    """Input: (models, samples, 3) in PAI 3, 4, 5 order."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 3 or not p.shape[0] or not p.shape[1] or p.shape[2] != 3:
        raise ValueError("Expected nonempty (models, samples, 3) probabilities")
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=2), 1):
        raise ValueError("Invalid probability vectors")
    w = np.ones(p.shape[0]) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (p.shape[0],) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Invalid weights")
    combined = np.average(p, axis=0, weights=w)
    return combined, np.array([3, 4, 5])[combined.argmax(axis=1)]
