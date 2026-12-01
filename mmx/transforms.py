"""Deterministic media transformations (no LLM ever touches these)."""
import numpy as np


def geometric_adstock(x: np.ndarray, decay: float, normalize: bool = True) -> np.ndarray:
    """a_t = x_t + decay * a_{t-1}. Normalised so total adstocked volume == total spend
    (keeps the coefficient interpretable in 'per $' terms)."""
    out = np.zeros_like(x, dtype=float)
    carry = 0.0
    for t, v in enumerate(x):
        carry = v + decay * carry
        out[t] = carry
    return out * (1 - decay) if normalize else out


def hill(x: np.ndarray, half_sat: float, slope: float = 1.0) -> np.ndarray:
    """Hill saturation: x^s / (x^s + K^s). Returns 0..1."""
    x = np.maximum(x, 0)
    return x ** slope / (x ** slope + half_sat ** slope + 1e-12)


def media_feature(spend: np.ndarray, decay: float, halfsat_mult: float, ref_mean: float | None = None,
                  slope: float = 1.0) -> np.ndarray:
    """adstock -> hill, with half-saturation expressed relative to the mean adstocked
    spend of the *reference* period, so curves stay stable when spend is scaled in scenarios."""
    a = geometric_adstock(spend, decay)
    ref = ref_mean if ref_mean is not None else (a[a > 0].mean() if (a > 0).any() else 1.0)
    return hill(a, halfsat_mult * ref, slope)
