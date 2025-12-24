"""
Fault Injection and Statistical Sampling

This module combines fault injection and sampling functionality:
- Bit-level stuck-at fault injection on FP32 weights
- Four statistical fault injection (SFI) campaign types
- Sample size computation using statistical equations

Originally split across fault_injector.py and sampler.py
"""

import torch
import numpy as np
import struct
from typing import List, Dict, Tuple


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
# Fault Injection
# ============================================================================


def inject_stuck_at(
    model: torch.nn.Module,
    layer_name: str,
    weight_index: Tuple[int, ...],
    bit_i: int,
    sa_val: int,
) -> None:
    """
    Inject permanent stuck-at fault into a specific weight.

    Implements bit-level stuck-at-0/stuck-at-1 on FP32 weights:
    - Convert float32 weight → 32-bit int representation
    - Force bit i to 0 or 1
    - Convert back to float32
    - Keep the fault permanent for the evaluation run

    Args:
        model: PyTorch model
        layer_name: Name of the layer (e.g., 'conv1', 'layer1.0.conv1')
        weight_index: Tuple of indices for weight location
        bit_i: Bit position (0-31, where 0 is LSB)
        sa_val: Stuck-at value (0 or 1)
    """
    # Get module
    parts = layer_name.split(".")
    module = model
    for part in parts:
        module = getattr(module, part)

    # Get current weight value
    original = module.weight.data[weight_index].item()

    # Convert to bits
    bits = float32_to_bits(original)

    # Apply stuck-at fault
    mask = 1 << bit_i
    if sa_val == 0:
        bits = bits & ~mask  # Force bit to 0
    else:
        bits = bits | mask  # Force bit to 1

    # Convert back and update (permanent)
    faulty = bits_to_float32(bits)
    module.weight.data[weight_index] = faulty


def get_population_size(model: torch.nn.Module, layer_name: str = None):
    """
    Calculate fault population: N(i,l) = (#weights in layer l) × 2 (SA0 + SA1)

    Args:
        model: PyTorch model
        layer_name: Optional specific layer name

    Returns:
        Dict with population sizes per layer
    """
    populations = {}

    for name, module in model.named_modules():
        if hasattr(module, "weight") and module.weight is not None:
            if layer_name is None or name == layer_name:
                num_weights = module.weight.data.numel()
                populations[name] = num_weights * 2  # SA0 + SA1

    return populations


# ============================================================================
# Sample Size Computation
# ============================================================================


def compute_sample_size_eq1(N: int, e: float, t: float, p: float) -> int:
    """
    Eq. (1): Sample size with finite population correction

    n = N / (1 + (e^2 * (N-1)) / (t^2 * p * (1-p)))

    Args:
        N: Population size
        e: Error margin
        t: t-statistic (e.g., 1.96 for 95% confidence)
        p: Probability (proportion)

    Returns:
        Sample size n
    """
    if N <= 0:
        return 0

    # Avoid division by zero when p is 0 or 1 or NaN
    if p <= 0 or p >= 1 or np.isnan(p):
        p = 0.5

    numerator = N
    denominator = 1 + (e**2 * (N - 1)) / (t**2 * p * (1 - p))
    n = numerator / denominator

    # Handle potential NaN
    if np.isnan(n):
        return 0

    return int(np.ceil(n))


def compute_sample_size_eq3(N_il: int, e: float, t: float, p: float) -> int:
    """
    Eq. (3): Bit-level subpopulation sample size

    n(i,l) = N(i,l) / (1 + (e^2 * (N(i,l)-1)) / (t^2 * p * (1-p)))

    Args:
        N_il: Population size for bit i in layer l
        e: Error margin
        t: t-statistic
        p: Probability (bit criticality)

    Returns:
        Sample size n(i,l)
    """
    return compute_sample_size_eq1(N_il, e, t, p)


# ============================================================================
# Bit Criticality Computation
# ============================================================================


def compute_bit_criticality(weights: torch.Tensor) -> np.ndarray:
    """
    Eq. (4) & (5): Compute data-aware bit criticality p(i)

    Eq. (4): D_avg(i) = D_{0->1}(i) * f_0(i) + D_{1->0}(i) * f_1(i)
    Eq. (5): p(i) = a + (D_avg(i) - D_avg_min) * (b-a) / (D_avg_max - D_avg_min)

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

        # Count f_0(i) and f_1(i): fraction of weights with bit i = 0 or 1
        n_bit_0 = np.sum(bits_i == 0)
        n_bit_1 = np.sum(bits_i == 1)
        total = len(bits_i)

        f_0 = n_bit_0 / total
        f_1 = n_bit_1 / total

        # Compute distance metrics D_{0->1} and D_{1->0}
        # D_{0->1}(i): average change when flipping bit i from 0 to 1
        # D_{1->0}(i): average change when flipping bit i from 1 to 0

        # Use higher precision to avoid overflow
        D_0to1_sum = np.float64(0.0)
        D_1to0_sum = np.float64(0.0)
        count_0to1 = 0
        count_1to0 = 0

        for j, (w_orig, b_orig) in enumerate(zip(weights_flat, bits_array)):
            # Flip bit i
            b_flipped = b_orig ^ bit_mask
            w_flipped = struct.unpack(">f", struct.pack(">I", b_flipped))[0]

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


# ============================================================================
# Helper Functions
# ============================================================================


def get_layer_info(model: torch.nn.Module) -> Dict[str, Dict]:
    """
    Extract layer information from model.

    Returns:
        Dict mapping layer_name -> {
            'num_weights': int,
            'weights': torch.Tensor,
            'shape': tuple
        }
    """
    layer_info = {}

    for name, module in model.named_modules():
        if hasattr(module, "weight") and module.weight is not None:
            layer_info[name] = {
                "num_weights": module.weight.data.numel(),
                "weights": module.weight.data,
                "shape": module.weight.data.shape,
            }

    return layer_info


# ============================================================================
# Statistical Fault Injection Campaigns
# ============================================================================


def network_wise_sfi(
    model: torch.nn.Module, e: float = 0.05, t: float = 1.96, p: float = 0.5
) -> List[Dict]:
    """
    Network-wise SFI: One sample size for whole network using Eq.(1)

    Args:
        model: PyTorch model
        e: Error margin
        t: t-statistic
        p: Probability

    Returns:
        List of fault specifications: [{'layer': str, 'weight_idx': tuple, 'bit': int, 'sa_val': int}, ...]
    """
    layer_info = get_layer_info(model)

    # Total population: sum over all layers, all bits, SA0+SA1
    N_total = sum(info["num_weights"] for info in layer_info.values()) * 32 * 2

    # Compute sample size for entire network
    n = compute_sample_size_eq1(N_total, e, t, p)

    # Generate n random faults across entire network
    faults = []
    layer_names = list(layer_info.keys())
    layer_weights = [layer_info[name]["num_weights"] for name in layer_names]
    layer_probs = np.array(layer_weights, dtype=float) / sum(layer_weights)

    for _ in range(n):
        # Randomly select layer (weighted by number of weights)
        layer_name = np.random.choice(layer_names, p=layer_probs)
        info = layer_info[layer_name]

        # Randomly select weight index
        weight_idx = tuple(np.random.randint(0, s) for s in info["shape"])

        # Randomly select bit (0-31)
        bit = np.random.randint(0, 32)

        # Randomly select SA0 or SA1
        sa_val = np.random.randint(0, 2)

        faults.append(
            {
                "layer": layer_name,
                "weight_idx": weight_idx,
                "bit": bit,
                "sa_val": sa_val,
            }
        )

    return faults


def layer_wise_sfi(
    model: torch.nn.Module, e: float = 0.05, t: float = 1.96, p: float = 0.5
) -> List[Dict]:
    """
    Layer-wise SFI: One sample size per layer using Eq.(1)

    Args:
        model: PyTorch model
        e: Error margin
        t: t-statistic
        p: Probability

    Returns:
        List of fault specifications
    """
    layer_info = get_layer_info(model)
    faults = []

    for layer_name, info in layer_info.items():
        # Population for this layer: num_weights × 32 bits × 2 (SA0+SA1)
        N_layer = info["num_weights"] * 32 * 2

        # Compute sample size for this layer
        n_layer = compute_sample_size_eq1(N_layer, e, t, p)

        # Generate n_layer random faults for this layer
        for _ in range(n_layer):
            # Randomly select weight index
            weight_idx = tuple(np.random.randint(0, s) for s in info["shape"])

            # Randomly select bit (0-31)
            bit = np.random.randint(0, 32)

            # Randomly select SA0 or SA1
            sa_val = np.random.randint(0, 2)

            faults.append(
                {
                    "layer": layer_name,
                    "weight_idx": weight_idx,
                    "bit": bit,
                    "sa_val": sa_val,
                }
            )

    return faults


def data_unaware_sfi(
    model: torch.nn.Module, e: float = 0.05, t: float = 1.96, p: float = 0.5
) -> List[Dict]:
    """
    Data-unaware SFI: Per (layer, bit) using Eq.(3) with p=0.5

    Args:
        model: PyTorch model
        e: Error margin
        t: t-statistic
        p: Probability (fixed at 0.5 for data-unaware)

    Returns:
        List of fault specifications
    """
    layer_info = get_layer_info(model)
    faults = []

    for layer_name, info in layer_info.items():
        # For each bit position
        for bit_i in range(32):
            # Population N(i,l) for bit i in layer l: num_weights × 2 (SA0+SA1)
            N_il = info["num_weights"] * 2

            # Compute sample size using Eq.(3) with p=0.5
            n_il = compute_sample_size_eq3(N_il, e, t, p)

            # Generate n_il faults for this (layer, bit) combination
            for _ in range(n_il):
                # Randomly select weight index
                weight_idx = tuple(np.random.randint(0, s) for s in info["shape"])

                # Randomly select SA0 or SA1
                sa_val = np.random.randint(0, 2)

                faults.append(
                    {
                        "layer": layer_name,
                        "weight_idx": weight_idx,
                        "bit": bit_i,
                        "sa_val": sa_val,
                    }
                )

    return faults


def data_aware_sfi(
    model: torch.nn.Module, e: float = 0.05, t: float = 1.96
) -> List[Dict]:
    """
    Data-aware SFI: Per (layer, bit) using Eq.(3) with p(i) from weight distribution

    Uses Eq.(4)-(5) to compute bit criticality p(i) from weights.

    Args:
        model: PyTorch model
        e: Error margin
        t: t-statistic

    Returns:
        List of fault specifications
    """
    layer_info = get_layer_info(model)
    faults = []

    for layer_name, info in layer_info.items():
        # Compute bit criticality p(i) for this layer using Eq.(4)-(5)
        p_i = compute_bit_criticality(info["weights"])

        # For each bit position
        for bit_i in range(32):
            # Population N(i,l) for bit i in layer l: num_weights × 2 (SA0+SA1)
            N_il = info["num_weights"] * 2

            # Compute sample size using Eq.(3) with data-aware p(i)
            n_il = compute_sample_size_eq3(N_il, e, t, p_i[bit_i])

            # Generate n_il faults for this (layer, bit) combination
            for _ in range(n_il):
                # Randomly select weight index
                weight_idx = tuple(np.random.randint(0, s) for s in info["shape"])

                # Randomly select SA0 or SA1
                sa_val = np.random.randint(0, 2)

                faults.append(
                    {
                        "layer": layer_name,
                        "weight_idx": weight_idx,
                        "bit": bit_i,
                        "sa_val": sa_val,
                    }
                )

    return faults


def generate_fault_campaign(
    model: torch.nn.Module,
    campaign_type: str,
    e: float = 0.05,
    t: float = 1.96,
    p: float = 0.5,
) -> List[Dict]:
    """
    Generate fault injection campaign.

    Implements four FI campaign types:
    1. Network-wise SFI: one sample size for whole network using Eq.(1)
    2. Layer-wise SFI: one sample size per layer using Eq.(1)
    3. Data-unaware SFI: per (layer, bit) using Eq.(3) with p=0.5
    4. Data-aware SFI: per (layer, bit) using Eq.(3) with p(i) from weight distribution

    Args:
        model: PyTorch model
        campaign_type: One of ['network_wise', 'layer_wise', 'data_unaware', 'data_aware']
        e: Error margin
        t: t-statistic
        p: Probability (used for network_wise, layer_wise, data_unaware)

    Returns:
        List of fault specifications
    """
    if campaign_type == "network_wise":
        return network_wise_sfi(model, e, t, p)
    elif campaign_type == "layer_wise":
        return layer_wise_sfi(model, e, t, p)
    elif campaign_type == "data_unaware":
        return data_unaware_sfi(model, e, t, p)
    elif campaign_type == "data_aware":
        return data_aware_sfi(model, e, t)
    else:
        raise ValueError(f"Unknown campaign type: {campaign_type}")
