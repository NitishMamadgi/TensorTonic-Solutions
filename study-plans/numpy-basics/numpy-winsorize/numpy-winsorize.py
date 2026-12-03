import numpy as np

def winsorize(data: list, lo_q: float, hi_q: float) -> np.ndarray:
    """
    Returns float64 slices of clipped values, lower mask, and upper mask.
    """
    
    arr = np.array(data, dtype=np.float64) #m,n
    arr_per = np.percentile(arr, [lo_q, hi_q], axis=0) #2,n
    arr_clip = np.clip(arr, arr_per[0], arr_per[1])  #m,n

    #m,n 1,n 
    lo_mask = (arr<arr_per[0]).astype(np.float64)
    hi_mask = (arr>arr_per[1]).astype(np.float64)

    return np.stack([arr_clip, lo_mask, hi_mask])
    

    