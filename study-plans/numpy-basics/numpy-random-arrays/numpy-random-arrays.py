import numpy as np

def generate_random_array(shape: list, kind: str, seed: int) -> np.ndarray:
    """
    Returns a seeded 2D float64 random array with the requested shape.
    """
    gen = np.random.default_rng(seed)

    if kind=="uniform":
        return gen.random(shape).astype(np.float64)

    elif kind=="normal":
        return gen.standard_normal(shape).astype(np.float64)

    else:
        return None