import numpy as np

def compare_correlations(a: list, b: list) -> np.ndarray:
    """
    Returns float64 correlation matrices for a, b, and their combined rows.
    """
    arr = np.array(a, dtype=np.float64) #m,n
    brr = np.array(b, dtype=np.float64) #m,n
    abr = np.concatenate([arr, brr], axis=0)

    arr_cor = np.corrcoef(arr, rowvar=False)
    brr_cor = np.corrcoef(brr, rowvar=False)
    abr_cor = np.corrcoef(abr, rowvar=False)

    return np.stack([arr_cor, brr_cor, abr_cor])

    
    