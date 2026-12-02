import numpy as np

def reshape_array(data: list, operation: str) -> np.ndarray:
    """
    Returns a float64 array with the shape selected by operation.
    """
    data_array = np.array(data, dtype=np.float64)
    
    if operation=="flatten":
        return data_array.flatten()

    elif operation=="transpose":
        return np.transpose(data_array)

    elif operation=="add_batch":
        return np.expand_dims(data_array, axis=0)
        
    else:
        return None
