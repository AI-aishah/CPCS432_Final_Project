import numpy as np
import pytest
from ensemble.weighted_voting import weighted_vote

def test_equal_and_weighted():
    p = [[[0.8, 0.1, 0.1]], [[0.1, 0.8, 0.1]]]
    combined, labels = weighted_vote(p, [1, 3])
    assert np.allclose(combined, [[0.275, 0.625, 0.1]])
    assert labels.tolist() == [4]
    assert np.allclose(weighted_vote(p)[0], [[0.45, 0.45, 0.1]])

def test_invalid_weights():
    with pytest.raises(ValueError):
        weighted_vote([[[0.2, 0.3, 0.5]]], [0])
