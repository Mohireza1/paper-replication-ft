"""
Statistical Utilities and Data-Aware Bit Criticality

This module combines statistical functions and bit criticality computation:
- Sample size computation using statistical equations
- Confidence interval estimation
- Data-aware bit criticality pipeline (computing p(i) from weight distribution)

Originally split across stats.py and data_aware.py
"""

import torch
import numpy as np
import struct
import os
from typing import Dict, List, Tuple
from scipy import stats as scipy_stats


# ============================================================================
# Bit Manipulation Utilities
# ============================================================================


def float32_to_bits(value: float) -> int:
    """Convert float32 to 32-bit integer representation."""
    return struct.unpack(">I", struct.pack(">f", value))[0]


def bits_to_float32(bits: int) -> float:
    """Convert 32-bit integer back to float32."""
    return struct.unpack(">f", struct.pack(">I", bits))[0]


# ============================================================================
# Sample Size Computation
# ============================================================================


def sample_size_eq1(N: int, e: float, t: float, p: float) -> int:
    """
    Eq. (1): Sample size with finite population correction

    n = N / (1 + (e^2 * (N-1)) / (t^2 * p * (1-p)))

    Where:
    - N: Population size (total number of possible faults)
    - e: Error margin (e.g., 0.01 for 1%)
    - t: t-statistic for confidence level (e.g., 2.576 for 99%)
    - p: Proportion/probability (e.g., 0.5 for binomial, or p(i) for data-aware)

    Returns:
        Sample size n (number of faults to inject)
    """
    if N <= 0:
        return 0

    # Avoid division by zero when p is 0 or 1
    if p <= 0 or p >= 1:
        p = 0.5

    numerator = N
    denominator = 1 + (e**2 * (N - 1)) / (t**2 * p * (1 - p))
    n = numerator / denominator

    return int(np.ceil(n))


def sample_size_eq3(
    N_il: Dict[Tuple[int, int], int],
    e: float,
    t: float,
    p_il: Dict[Tuple[int, int], float],
) -> Tuple[Dict[Tuple[int, int], int], int]:
    """
    Eq. (3): Bit-level subpopulation sample sizes and total FI budget

    n(i,l) = N(i,l) / (1 + (e^2 * (N(i,l)-1)) / (t^2 * p * (1-p)))
    n_TOT = sum_{l=0}^{L-1} sum_{i=0}^{I-1} n(i,l)

    Args:
        N_il: Dict mapping (bit_i, layer_l) -> population size N(i,l)
        e: Error margin
        t: t-statistic for confidence level
        p_il: Dict mapping (bit_i, layer_l) -> probability p (or p(i) for data-aware)

    Returns:
        Tuple of (n_il_dict, n_TOT) where:
            - n_il_dict: Dict mapping (bit_i, layer_l) -> sample size n(i,l)
            - n_TOT: Total sample size across all bits and layers
    """
    n_il = {}
    n_TOT = 0

    for (i, l), N in N_il.items():
        # Get probability for this (bit, layer) combination
        p = p_il.get((i, l), 0.5)

        # Compute sample size using Eq.(1)
        n = sample_size_eq1(N, e, t, p)

        n_il[(i, l)] = n
        n_TOT += n

    return n_il, n_TOT


# ============================================================================
# Statistical Functions
# ============================================================================


def compute_t_statistic(confidence: float) -> float:
    """
    Compute t-statistic for given confidence level.

    Args:
        confidence: Confidence level (e.g., 0.99 for 99%)

    Returns:
        t-statistic value
    """
    # For large samples, use normal distribution (z-score)
    # alpha = 1 - confidence
    # Two-tailed test: alpha/2 on each side
    alpha = 1 - confidence
    t = scipy_stats.norm.ppf(1 - alpha / 2)
    return t


def compute_error_margin(n: int, p: float, t: float) -> float:
    """
    Compute error margin from sample size.

    From Eq. (1): e = t * sigma / sqrt(n)
    From Eq. (2): sigma^2 = n * p * (1-p) (but sigma for proportion is sqrt(p*(1-p)))

    For binomial proportion estimation:
    e = t * sqrt(p * (1-p) / n)

    Args:
        n: Sample size
        p: Observed proportion (critical fault rate)
        t: t-statistic

    Returns:
        Error margin e
    """
    if n <= 0:
        return float("inf")

    # Standard error of proportion
    se = np.sqrt(p * (1 - p) / n)

    # Error margin
    e = t * se

    return e


def compute_confidence_interval(
    n_critical: int, n_total: int, confidence: float = 0.99
) -> Tuple[float, float, float]:
    """
    Compute confidence interval for critical fault rate.

    Args:
        n_critical: Number of critical faults observed
        n_total: Total number of faults injected (sample size)
        confidence: Confidence level (default 0.99 for 99%)

    Returns:
        Tuple of (p_hat, lower_bound, upper_bound) where:
            - p_hat: Estimated critical fault rate (point estimate)
            - lower_bound: Lower bound of confidence interval
            - upper_bound: Upper bound of confidence interval
    """
    if n_total <= 0:
        return 0.0, 0.0, 0.0

    # Point estimate: observed proportion
    p_hat = n_critical / n_total

    # t-statistic for confidence level
    t = compute_t_statistic(confidence)

    # Error margin
    e = compute_error_margin(n_total, p_hat, t)

    # Confidence interval
    lower_bound = max(0.0, p_hat - e)
    upper_bound = min(1.0, p_hat + e)

    return p_hat, lower_bound, upper_bound


def get_sfi_config(confidence: float = 0.99, error_margin: float = 0.01) -> Dict:
    """
    Get SFI configuration parameters.

    Configuration for SFI runs:
    - e = 1% (0.01) error margin
    - confidence = 99% (t = 2.576)
    - p = 0.5 for data-unaware
    - p(i) from data-aware pipeline

    Args:
        confidence: Confidence level (default 0.99 for 99%)
        error_margin: Error margin (default 0.01 for 1%)

    Returns:
        Dict with keys: 'e', 't', 'confidence'
    """
    t = compute_t_statistic(confidence)

    return {"e": error_margin, "t": t, "confidence": confidence}


def estimate_critical_fault_rate(
    faults_injected: List[Dict], critical_results: List[bool], confidence: float = 0.99
) -> Dict:
    """
    Estimate critical fault rate with confidence interval.

    Args:
        faults_injected: List of fault specifications
        critical_results: List of boolean indicating if each fault was critical
        confidence: Confidence level (default 0.99)

    Returns:
        Dict with keys:
            - 'n_total': Total faults injected
            - 'n_critical': Number of critical faults
            - 'rate': Estimated critical fault rate
            - 'ci_lower': Lower bound of confidence interval
            - 'ci_upper': Upper bound of confidence interval
            - 'error_margin': Error margin
            - 'confidence': Confidence level used
    """
    n_total = len(faults_injected)
    n_critical = sum(critical_results)

    p_hat, ci_lower, ci_upper = compute_confidence_interval(
        n_critical, n_total, confidence
    )

    t = compute_t_statistic(confidence)
    e = compute_error_margin(n_total, p_hat, t)

    return {
        "n_total": n_total,
        "n_critical": n_critical,
        "rate": p_hat,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "error_margin": e,
        "confidence": confidence,
    }


# ============================================================================
# Data-Aware Bit Criticality
# ============================================================================


def compute_bit_criticality(weights: torch.Tensor) -> np.ndarray:
    """
    Compute data-aware bit criticality p(i) for a single layer.

    Implements Section III-B: computing p(i) from weight distribution.

    For each bit position i (0..31):
    1. Compute bit frequency: f_0(i), f_1(i)
    2. Compute average distance when flipping bits:
       - D_{0→1}(i) = avg(|w - w_faulty|) when bit i forced 0→1
       - D_{1→0}(i) similarly for 1→0
    3. Combine using Eq.(4): D_avg(i) = D_{0→1}(i)*f_0(i) + D_{1→0}(i)*f_1(i)
    4. Normalize using Eq.(5): p(i) via min-max to [a, b]

    Args:
        weights: Weight tensor from a layer

    Returns:
        Array of p(i) for each bit position i=0..31
    """
    # Flatten weights
    weights_flat = weights.flatten().cpu().numpy()

    # Convert all weights to bit representation
    bits_array = np.array(
        [float32_to_bits(float(w)) for w in weights_flat], dtype=np.uint32
    )

    # For each bit position i (0-31)
    D_avg = np.zeros(32)

    for i in range(32):
        # Extract bit i for all weights
        bit_mask = 1 << i
        bits_i = (bits_array & bit_mask) >> i  # 0 or 1

        # Compute f_0(i) and f_1(i): fraction of weights with bit i = 0 or 1
        n_bit_0 = np.sum(bits_i == 0)
        n_bit_1 = np.sum(bits_i == 1)
        total = len(bits_i)

        f_0 = n_bit_0 / total
        f_1 = n_bit_1 / total

        # Compute distance metrics D_{0→1} and D_{1→0}
        # D_{0→1}(i): average change when flipping bit i from 0 to 1
        # D_{1→0}(i): average change when flipping bit i from 1 to 0

        # Use higher precision to avoid overflow
        D_0to1_sum = np.float64(0.0)
        D_1to0_sum = np.float64(0.0)
        count_0to1 = 0
        count_1to0 = 0

        for j, (w_orig, b_orig) in enumerate(zip(weights_flat, bits_array)):
            # Flip bit i
            b_flipped = b_orig ^ bit_mask
            w_flipped = bits_to_float32(b_flipped)

            # Distance is absolute change in weight value
            delta = abs(w_flipped - w_orig)

            # Skip if delta is inf, nan, or too large
            if not np.isfinite(delta) or delta > 1e30:
                continue

            if bits_i[j] == 0:
                # Bit is 0, so flip is 0→1
                D_0to1_sum += np.float64(delta)
                count_0to1 += 1
            else:
                # Bit is 1, so flip is 1→0
                D_1to0_sum += np.float64(delta)
                count_1to0 += 1

        # Average distances
        if count_0to1 > 0:
            D_0to1 = float(D_0to1_sum / count_0to1)
        else:
            D_0to1 = 0.0

        if count_1to0 > 0:
            D_1to0 = float(D_1to0_sum / count_1to0)
        else:
            D_1to0 = 0.0

        # Eq. (4): weighted average distance
        D_avg[i] = D_0to1 * f_0 + D_1to0 * f_1

    # Eq. (5): min-max normalization to [a, b]
    # Paper uses [0, 0.5] with outliers treated as p=0.5
    a = 0.0
    b = 0.5

    # Handle inf/nan values in D_avg
    D_avg = np.nan_to_num(D_avg, nan=0.0, posinf=0.0, neginf=0.0)

    D_avg_min = np.min(D_avg)
    D_avg_max = np.max(D_avg)

    if D_avg_max == D_avg_min or np.isinf(D_avg_max) or np.isinf(D_avg_min):
        # All bits have same criticality or invalid values
        p_i = np.full(32, 0.5)
    else:
        p_i = a + (D_avg - D_avg_min) * (b - a) / (D_avg_max - D_avg_min)
        # Clip to valid range and handle any remaining inf/nan
        p_i = np.clip(p_i, 0.01, 0.99)
        p_i = np.nan_to_num(p_i, nan=0.5, posinf=0.5, neginf=0.5)

    return p_i


def compute_model_bit_criticality(model: torch.nn.Module) -> Dict[str, np.ndarray]:
    """
    Compute bit criticality p(i) for all layers in the model.

    Args:
        model: PyTorch model

    Returns:
        Dict mapping layer_name -> p[32] array
    """
    criticality = {}

    for name, module in model.named_modules():
        if hasattr(module, "weight") and module.weight is not None:
            p_i = compute_bit_criticality(module.weight.data)
            criticality[name] = p_i

    return criticality


def save_bit_criticality(criticality: Dict[str, np.ndarray], filepath: str):
    """
    Save bit criticality data to disk.

    Args:
        criticality: Dict mapping layer_name -> p[32] array
        filepath: Path to save file (will use .npz format)
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Save as compressed numpy archive
    np.savez_compressed(filepath, **criticality)


def load_bit_criticality(filepath: str) -> Dict[str, np.ndarray]:
    """
    Load bit criticality data from disk.

    Args:
        filepath: Path to saved file

    Returns:
        Dict mapping layer_name -> p[32] array
    """
    data = np.load(filepath)
    return {key: data[key] for key in data.files}


def compute_and_save_bit_criticality(
    model: torch.nn.Module, model_name: str, save_dir: str = "./bit_criticality"
) -> Dict[str, np.ndarray]:
    """
    Compute and save bit criticality for a model.

    Args:
        model: PyTorch model
        model_name: Name of the model (used for filename)
        save_dir: Directory to save files

    Returns:
        Dict mapping layer_name -> p[32] array
    """
    # Compute bit criticality
    criticality = compute_model_bit_criticality(model)

    # Save to disk
    filepath = os.path.join(save_dir, f"{model_name}_bit_criticality.npz")
    save_bit_criticality(criticality, filepath)

    return criticality
