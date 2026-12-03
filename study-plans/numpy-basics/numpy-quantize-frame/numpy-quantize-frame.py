import numpy as np

def quantize_and_frame(data: list, decimals: int, pad_width: int) -> np.ndarray:
    """
    Returns float64 slices of rounded, floored, and ceiling-rounded values with zero borders.
    """
    arr = np.array(data).astype(np.float64)
    rnd = np.pad(np.round(arr, decimals), pad_width, mode="constant")
    flr = np.pad(np.floor(arr), pad_width, mode="constant")
    cel = np.pad(np.ceil(arr), pad_width, mode="constant")

    return np.stack([rnd, flr, cel])