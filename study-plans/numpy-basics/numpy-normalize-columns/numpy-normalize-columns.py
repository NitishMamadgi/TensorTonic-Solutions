import numpy as np

def normalize(data: list) -> np.ndarray:
    """
    Returns a float64 matrix standardized independently by column.
    """
    arr = np.array(data, dtype=np.float64)

    mn = np.mean(arr, axis=0)
    sig = np.std(arr, axis=0)

    return (arr - mn)/sig
   

