import numpy as np

def normalize(data: list) -> np.ndarray:
    """
    Returns a float64 matrix standardized independently by column.
    """
    arr = np.array(data, dtype=np.float64)  #m,n

    mean = np.mean(arr, axis=0)  #m
    std = np.std(arr, axis=0)    

    return (arr - mean)/std

