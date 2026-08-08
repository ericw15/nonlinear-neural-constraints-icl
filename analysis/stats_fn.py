from typing import Tuple

import numpy as np


def mean_ci(data: np.ndarray, axis: int | Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate the mean and 95% confidence interval of the data.

    :param data: np.ndarray of arbitrary shape.
    :param axis: int or tuple of ints, axis/axes over which to compute mean and CI.
    """
    mean = np.mean(data, axis=axis)
    if isinstance(axis, int):
        n = data.shape[axis]
    else:
        n = np.prod([data.shape[a] for a in axis])
    std_err = np.std(data, axis=axis) / np.sqrt(n)
    ci = 1.96 * std_err
    return mean, ci
