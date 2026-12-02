import numpy as np

def original_and_clipped(data: list, row_idx: int, lo: float, hi: float) -> np.ndarray:
    """
    Returns a (2, n) float64 array: original row, then clipped row.
    """
    arr = np.array(data).astype(np.float64)

    row = arr[row_idx]

    clipped_row = np.clip(row, lo, hi)

    return np.stack([row, clipped_row]).astype(np.float64)