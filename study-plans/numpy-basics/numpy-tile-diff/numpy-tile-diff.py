import numpy as np

def tile_diff(data: list, reps: int) -> np.ndarray:
    """
    Returns float64 slices of tiled values and next-row differences with a final zero row.
    """
    arr = np.array(data, dtype=np.float64)
    a_tile = np.tile(arr, (reps,1))
    a_diff = np.pad(np.diff(a_tile, axis=0), ((0,1), (0,0)), mode='constant')

    return np.stack([a_tile, a_diff])
