import numpy as np

def scale_rows(data: list, weights: list) -> np.ndarray:
    """
    Returns a float64 matrix with each row multiplied by its weight.
    """
    arr = np.array(data, dtype=np.float64)    #m,n 
    wei = np.array(weights, dtype=np.float64) #m

    return np.expand_dims(wei, axis=1)*arr
