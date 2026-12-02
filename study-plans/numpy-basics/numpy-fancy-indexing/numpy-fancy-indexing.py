import numpy as np

def select_by_index(arr: list, indices: list, axis: int) -> np.ndarray:
    """
    Returns a 2D float64 array of the selected rows or columns.
    """
    nd_arr = np.array(arr).astype(np.float64)

    if axis==0:
        return (nd_arr[indices,:])

    if axis==1:
        return (nd_arr[:,indices])