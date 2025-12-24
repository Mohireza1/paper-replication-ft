"""
Visualization and Table Generation

This module combines plotting and table generation functionality:
- Generate all figures from the paper
- Generate tables with layer statistics and comparisons

Originally split across plots.py and make_tables.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
import os
import struct
import torch
import glob
from typing import Dict, List, Tuple

from utilities import compute_model_bit_criticality, float32_to_bits


def setup_plot_style():
    """Set up consistent plot styling."""
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    plt.rcParams["legend.fontsize"] = 9
    plt.rcParams["figure.titlesize"] = 13
    sns.set_palette("husl")


def fig1_theoretical_background(output_path: str = "./fig1.png"):
    """
    Fig. 1: Theoretical background

    Left: p*(1-p) vs p curve (shows why p=0.5 is worst case for sample size)
    Right: Subpopulation diagram (layer/bit structure)

    Args:
        output_path: Path to save figure
    """
    fig = plt.figure(figsize=(12, 4))
    gs = GridSpec(1, 2, figure=fig, wspace=0.3)

    # Left plot: p*(1-p) curve
    ax1 = fig.add_subplot(gs[0, 0])
    p_values = np.linspace(0.01, 0.99, 100)
    variance = p_values * (1 - p_values)

    ax1.plot(p_values, variance, "b-", linewidth=2)
    ax1.axvline(x=0.5, color="r", linestyle="--", label="p=0.5 (worst case)")
    ax1.axhline(y=0.25, color="r", linestyle="--", alpha=0.3)
    ax1.set_xlabel("Probability p")
    ax1.set_ylabel("Variance: p(1-p)")
    ax1.set_title("Binomial Variance vs Probability")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.text(0.5, 0.26, "max = 0.25", ha="center", fontsize=9, color="red")

    # Right plot: Subpopulation diagram
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("Bit-Level Subpopulations")

    # Draw layer boxes
    layer_colors = ["#FFE5B4", "#B4E5FF", "#FFB4E5"]
    layer_names = ["Layer 0", "Layer 1", "Layer l"]

    for i, (name, color) in enumerate(zip(layer_names, layer_colors)):
        y_pos = 8 - i * 2.5
        # Layer box
        rect = mpatches.Rectangle(
            (0.5, y_pos),
            3,
            1.5,
            linewidth=2,
            edgecolor="black",
            facecolor=color,
            alpha=0.6,
        )
        ax2.add_patch(rect)
        ax2.text(
            2,
            y_pos + 0.75,
            name,
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=10,
        )

        # Bit positions
        for j in range(3):
            bit_x = 5 + j * 1.5
            bit_rect = mpatches.Rectangle(
                (bit_x, y_pos + 0.2),
                1,
                1.1,
                linewidth=1,
                edgecolor="gray",
                facecolor="lightgray",
                alpha=0.5,
            )
            ax2.add_patch(bit_rect)
            if i == 0:
                bit_label = f"bit {j}" if j < 2 else "..31"
                ax2.text(
                    bit_x + 0.5,
                    y_pos + 0.75,
                    bit_label,
                    ha="center",
                    va="center",
                    fontsize=8,
                )

        # Arrow
        ax2.arrow(
            3.6,
            y_pos + 0.75,
            0.6,
            0,
            head_width=0.2,
            head_length=0.2,
            fc="black",
            ec="black",
        )

    # Labels
    ax2.text(2, 9.5, "Network Layers", ha="center", fontweight="bold", fontsize=11)
    ax2.text(
        6.5,
        9.5,
        "Bit Positions (32 total)",
        ha="center",
        fontweight="bold",
        fontsize=11,
    )
    ax2.text(
        5,
        1,
        "N(i,l) = #weights × 2 (SA0+SA1)\nper bit i, layer l",
        ha="center",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="yellow", alpha=0.3),
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Fig. 1 saved to {output_path}")
    plt.close()


def compute_bit_frequencies(model: torch.nn.Module) -> Dict[str, np.ndarray]:
    """
    Compute bit frequencies f_0(i) and f_1(i) for all layers.

    Args:
        model: PyTorch model

    Returns:
        Dict mapping layer_name -> (f_0, f_1) arrays of shape (32,)
    """
    frequencies = {}

    for name, module in model.named_modules():
        if hasattr(module, "weight") and module.weight is not None:
            weights_flat = module.weight.data.flatten().cpu().numpy()
            bits_array = np.array(
                [float32_to_bits(float(w)) for w in weights_flat], dtype=np.uint32
            )

            f_0 = np.zeros(32)
            f_1 = np.zeros(32)

            for i in range(32):
                bit_mask = 1 << i
                bits_i = (bits_array & bit_mask) >> i
                f_0[i] = np.sum(bits_i == 0) / len(bits_i)
                f_1[i] = np.sum(bits_i == 1) / len(bits_i)

            frequencies[name] = (f_0, f_1)

    return frequencies


def fig3_bit_frequencies(model: torch.nn.Module, output_path: str = "./fig3.png"):
    """
    Fig. 3: Bit frequencies f_0(i) and f_1(i) across 32 bits for ResNet-20

    Args:
        model: ResNet-20 model
        output_path: Path to save figure
    """
    print("Generating Fig. 3 (bit frequencies)...")

    frequencies = compute_bit_frequencies(model)

    # Average across all layers
    all_f0 = []
    all_f1 = []
    for f_0, f_1 in frequencies.values():
        all_f0.append(f_0)
        all_f1.append(f_1)

    avg_f0 = np.mean(all_f0, axis=0)
    avg_f1 = np.mean(all_f1, axis=0)

    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(32)
    width = 0.35

    ax.bar(x - width / 2, avg_f0, width, label="f₀(i) - bit=0 frequency", alpha=0.8)
    ax.bar(x + width / 2, avg_f1, width, label="f₁(i) - bit=1 frequency", alpha=0.8)

    ax.set_xlabel("Bit Position i")
    ax.set_ylabel("Frequency")
    ax.set_title(
        "Bit Frequencies f₀(i) and f₁(i) for ResNet-20\n(averaged across all layers)"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(x)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Fig. 3 saved to {output_path}")
    plt.close()


def fig4_bit_criticality(
    resnet20_model: torch.nn.Module = None,
    mobilenet_model: torch.nn.Module = None,
    output_path: str = "./fig4.png",
):
    """
    Fig. 4: Computed p(i) for ResNet-20 and MobileNetV2

    Args:
        resnet20_model: ResNet-20 model
        mobilenet_model: MobileNetV2 model
        output_path: Path to save figure
    """
    print("Generating Fig. 4 (bit criticality p(i))...")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    models = [resnet20_model, mobilenet_model]
    model_names = ["ResNet-20", "MobileNetV2"]

    for ax, model, name in zip(axes, models, model_names):
        if model is None:
            ax.text(
                0.5,
                0.5,
                f"{name} model not provided",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(f"{name} - p(i)")
            continue

        print(f"Computing bit criticality for {name}...")
        criticality = compute_model_bit_criticality(model)

        # Average across all layers
        all_p = []
        for p_i in criticality.values():
            all_p.append(p_i)

        avg_p = np.mean(all_p, axis=0)
        std_p = np.std(all_p, axis=0)

        x = np.arange(32)
        ax.plot(x, avg_p, "o-", linewidth=2, markersize=4, label="Average p(i)")
        ax.fill_between(x, avg_p - std_p, avg_p + std_p, alpha=0.3, label="±1 std")
        ax.axhline(
            y=0.5, color="r", linestyle="--", alpha=0.5, label="p=0.5 (data-unaware)"
        )

        ax.set_xlabel("Bit Position i")
        ax.set_ylabel("Criticality p(i)")
        ax.set_title(f"{name} - Bit Criticality p(i)")
        ax.set_xticks(range(0, 32, 4))
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 0.6])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Fig. 4 saved to {output_path}")
    plt.close()


def fig5_layer_comparison(results_path: str, output_path: str = "./fig5.png"):
    """
    Fig. 5: Layer-wise vs data-aware comparison (per-layer criticality + error margins)

    Args:
        results_path: Path to results CSV file
        output_path: Path to save figure
    """
    print("Generating Fig. 5 (layer-wise comparison)...")

    # Load results
    if not os.path.exists(results_path):
        print(f"Warning: Results file not found at {results_path}")
        print("Skipping Fig. 5")
        return

    df = pd.read_csv(results_path)

    # Filter for layer-wise and data-aware campaigns
    campaigns = ["layer_wise", "data_aware"]

    fig, ax = plt.subplots(figsize=(12, 6))

    # Get unique layers
    layers = df["layer"].unique()
    layers = [l for l in layers if l != "all"][:10]  # Limit to first 10 layers

    x = np.arange(len(layers))
    width = 0.35

    for i, campaign in enumerate(campaigns):
        subset = df[df["campaign_type"] == campaign]

        # Average results per layer
        layer_stats = []
        for layer in layers:
            layer_data = subset[subset["layer"] == layer]
            if len(layer_data) > 0:
                mean_p = layer_data["p_hat"].mean()
                mean_error = layer_data["error_margin"].mean()
                layer_stats.append((mean_p, mean_error))
            else:
                layer_stats.append((0, 0))

        p_values = [s[0] for s in layer_stats]
        errors = [s[1] for s in layer_stats]

        ax.bar(
            x + i * width,
            p_values,
            width,
            yerr=errors,
            label=campaign.replace("_", "-"),
            alpha=0.8,
            capsize=3,
        )

    ax.set_xlabel("Layer")
    ax.set_ylabel("Critical Fault Rate")
    ax.set_title("Layer-wise vs Data-aware: Per-Layer Criticality with Error Margins")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(layers, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Fig. 5 saved to {output_path}")
    plt.close()


def fig6_statistical_comparison(
    results_path: str, layer_name: str = "conv1", output_path: str = "./fig6.png"
):
    """
    Fig. 6: ResNet-20 first layer - Statistical approach comparison

    Shows bars for exhaustive vs each statistical approach across S0-S9 samples
    with error bars and sample size line.

    Args:
        results_path: Path to sample results CSV
        layer_name: Layer to analyze
        output_path: Path to save figure
    """
    print("Generating Fig. 6 (statistical comparison)...")

    if not os.path.exists(results_path):
        print(f"Warning: Results file not found at {results_path}")
        print("Skipping Fig. 6")
        return

    df = pd.read_csv(results_path)

    # Filter for specific layer
    df = df[df["layer"] == layer_name]

    campaigns = ["network_wise", "layer_wise", "data_unaware", "data_aware"]
    campaign_labels = ["Network-wise", "Layer-wise", "Data-unaware", "Data-aware"]

    fig, ax1 = plt.subplots(figsize=(14, 6))

    # Secondary axis for sample size
    ax2 = ax1.twinx()

    x = np.arange(10)  # S0-S9
    width = 0.2

    colors = plt.cm.Set3(np.linspace(0, 1, len(campaigns)))

    for i, (campaign, label) in enumerate(zip(campaigns, campaign_labels)):
        subset = df[df["campaign_type"] == campaign].sort_values("sample_id")

        if len(subset) == 0:
            continue

        p_values = subset["p_hat"].values[:10]
        errors = subset["error_margin"].values[:10]
        n_values = subset["n_total"].values[:10]

        # Plot bars with error bars
        positions = x + i * width - 1.5 * width
        ax1.bar(
            positions,
            p_values,
            width,
            yerr=errors,
            label=label,
            alpha=0.8,
            capsize=2,
            color=colors[i],
        )

        # Plot sample size line (only for first campaign to avoid clutter)
        if i == 0:
            ax2.plot(x, n_values, "k--", linewidth=1, alpha=0.5, label="Sample size")

    ax1.set_xlabel("Sample ID (S0-S9)")
    ax1.set_ylabel("Critical Fault Rate (p̂)")
    ax2.set_ylabel("Sample Size (n)", rotation=270, labelpad=15)
    ax1.set_title(f"Statistical Sampling Comparison - Layer: {layer_name}")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"S{i}" for i in range(10)])
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax1.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Fig. 6 saved to {output_path}")
    plt.close()


def fig7_mobilenet_trends(results_path: str, output_path: str = "./fig7.png"):
    """
    Fig. 7: MobileNetV2 per-layer criticality - data-aware vs network-wise trend

    Args:
        results_path: Path to results CSV
        output_path: Path to save figure
    """
    print("Generating Fig. 7 (MobileNetV2 trends)...")

    if not os.path.exists(results_path):
        print(f"Warning: Results file not found at {results_path}")
        print("Skipping Fig. 7")
        return

    df = pd.read_csv(results_path)

    # Compare network-wise vs data-aware
    campaigns = ["network_wise", "data_aware"]

    fig, ax = plt.subplots(figsize=(14, 6))

    # Get all layers
    layers = sorted([l for l in df["layer"].unique() if l != "all"])

    for campaign in campaigns:
        subset = df[df["campaign_type"] == campaign]

        layer_means = []
        layer_errors = []

        for layer in layers:
            layer_data = subset[subset["layer"] == layer]
            if len(layer_data) > 0:
                layer_means.append(layer_data["p_hat"].mean())
                layer_errors.append(layer_data["error_margin"].mean())
            else:
                layer_means.append(0)
                layer_errors.append(0)

        x = np.arange(len(layers))
        label = campaign.replace("_", "-").title()

        ax.errorbar(
            x,
            layer_means,
            yerr=layer_errors,
            marker="o",
            label=label,
            capsize=3,
            alpha=0.8,
        )

    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Critical Fault Rate")
    ax.set_title(
        "MobileNetV2: Per-Layer Criticality Trends\n(Network-wise vs Data-aware)"
    )
    ax.set_xticks(range(0, len(layers), max(1, len(layers) // 10)))
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Fig. 7 saved to {output_path}")
    plt.close()


def generate_all_figures(
    resnet20_model: torch.nn.Module = None,
    mobilenet_model: torch.nn.Module = None,
    results_dir: str = "./results",
    output_dir: str = "./figures",
):
    """
    Generate all figures.

    Args:
        resnet20_model: ResNet-20 model
        mobilenet_model: MobileNetV2 model
        results_dir: Directory containing experiment results
        output_dir: Directory to save figures
    """
    os.makedirs(output_dir, exist_ok=True)

    setup_plot_style()

    print("=" * 60)
    print("Generating All Figures")
    print("=" * 60)

    # Fig. 1: Theoretical background
    fig1_theoretical_background(os.path.join(output_dir, "fig1.png"))

    # Fig. 3: Bit frequencies (requires ResNet-20)
    if resnet20_model is not None:
        fig3_bit_frequencies(resnet20_model, os.path.join(output_dir, "fig3.png"))
    else:
        print("\nWarning: ResNet-20 model not provided, skipping Fig. 3")

    # Fig. 4: Bit criticality
    fig4_bit_criticality(
        resnet20_model, mobilenet_model, os.path.join(output_dir, "fig4.png")
    )

    # Fig. 5: Layer comparison (requires results)
    # Try both quick and full results directories
    result_files = []
    for subdir in ["quick", "full", ""]:
        sample_results = os.path.join(results_dir, subdir, "sample_results_*.csv")
        result_files.extend(glob.glob(sample_results))

    if result_files:
        fig5_layer_comparison(result_files[0], os.path.join(output_dir, "fig5.png"))
    else:
        print("\nWarning: No results found, skipping Fig. 5")

    # Fig. 6: Statistical comparison (requires results from quick mode)
    quick_results = glob.glob(
        os.path.join(results_dir, "quick", "sample_results_*.csv")
    )
    if quick_results:
        fig6_statistical_comparison(
            quick_results[0], "conv1", os.path.join(output_dir, "fig6.png")
        )
    else:
        print("\nWarning: No quick mode results found, skipping Fig. 6")

    # Fig. 7: MobileNetV2 trends (requires full mode results)
    full_results = glob.glob(os.path.join(results_dir, "full", "sample_results_*.csv"))
    if full_results:
        fig7_mobilenet_trends(full_results[0], os.path.join(output_dir, "fig7.png"))
    elif result_files:
        # Fall back to any available results
        fig7_mobilenet_trends(result_files[0], os.path.join(output_dir, "fig7.png"))
    else:
        print("\nWarning: No results found, skipping Fig. 7")

    print("\n" + "=" * 60)
    print("All figures generated!")
    print("=" * 60)


if __name__ == "__main__":
    """
    Example usage:
    python plots.py
    """
    import argparse

    parser = argparse.ArgumentParser(description="Generate all figures")

    parser.add_argument(
        "--resnet20-checkpoint",
        type=str,
        default="./resnet20-12fca82f.th",
        help="Path to ResNet-20 checkpoint",
    )

    parser.add_argument(
        "--mobilenet-checkpoint",
        type=str,
        default=None,
        help="Path to MobileNetV2 checkpoint",
    )

    parser.add_argument(
        "--results-dir",
        type=str,
        default="./results",
        help="Directory containing experiment results",
    )

    parser.add_argument(
        "--output-dir", type=str, default="./figures", help="Directory to save figures"
    )

    parser.add_argument(
        "--device", type=str, default="cpu", help="Device to load models on"
    )

    args = parser.parse_args()

    # Load ResNet-20
    resnet20 = None
    if args.resnet20_checkpoint and os.path.exists(args.resnet20_checkpoint):
        try:
            from models import resnet20 as resnet20_fn

            resnet20 = resnet20_fn()
            checkpoint = torch.load(args.resnet20_checkpoint, map_location=args.device)

            if isinstance(checkpoint, dict):
                if "model_state_dict" in checkpoint:
                    state_dict = checkpoint["model_state_dict"]
                elif "state_dict" in checkpoint:
                    state_dict = checkpoint["state_dict"]
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint

            # Handle DataParallel 'module.' prefix
            new_state_dict = {}
            for k, v in state_dict.items():
                name = k[7:] if k.startswith("module.") else k
                new_state_dict[name] = v

            resnet20.load_state_dict(new_state_dict)
            resnet20.eval()
            print(f"Loaded ResNet-20 from {args.resnet20_checkpoint}")
        except Exception as e:
            print(f"Error loading ResNet-20: {e}")
            resnet20 = None

    # Load MobileNetV2
    mobilenet = None
    if args.mobilenet_checkpoint and os.path.exists(args.mobilenet_checkpoint):
        try:
            from models import MobileNetV2

            mobilenet = MobileNetV2(output_size=10)
            checkpoint = torch.load(args.mobilenet_checkpoint, map_location=args.device)

            if isinstance(checkpoint, dict):
                if "model_state_dict" in checkpoint:
                    state_dict = checkpoint["model_state_dict"]
                elif "state_dict" in checkpoint:
                    state_dict = checkpoint["state_dict"]
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint

            # Handle DataParallel 'module.' prefix
            new_state_dict = {}
            for k, v in state_dict.items():
                name = k[7:] if k.startswith("module.") else k
                new_state_dict[name] = v

            mobilenet.load_state_dict(new_state_dict)
            mobilenet.eval()
            print(f"Loaded MobileNetV2 from {args.mobilenet_checkpoint}")
        except Exception as e:
            print(f"Error loading MobileNetV2: {e}")
            mobilenet = None

    # Generate all figures
    generate_all_figures(resnet20, mobilenet, args.results_dir, args.output_dir)


# ============================================================================
# TABLE GENERATION (originally from make_tables.py)
# ============================================================================


import torch
import numpy as np
import pandas as pd
import os
from typing import Dict, Tuple

from utilities import sample_size_eq1, sample_size_eq3, get_sfi_config
from utilities import compute_model_bit_criticality


def get_layer_statistics(model: torch.nn.Module) -> pd.DataFrame:
    """
    Get layer-by-layer statistics: name, #parameters, population size.

    Args:
        model: PyTorch model

    Returns:
        DataFrame with columns: layer, num_params, N_exhaustive
    """
    layer_stats = []

    for name, module in model.named_modules():
        if hasattr(module, "weight") and module.weight is not None:
            num_params = module.weight.data.numel()
            # N = num_params × 32 bits × 2 (SA0 + SA1)
            N_exhaustive = num_params * 32 * 2

            layer_stats.append(
                {"layer": name, "num_params": num_params, "N_exhaustive": N_exhaustive}
            )

    return pd.DataFrame(layer_stats)


def compute_network_wise_sample_size(
    model: torch.nn.Module, e: float = 0.01, t: float = 2.576, p: float = 0.5
) -> int:
    """
    Compute network-wise sample size using Eq.(1).

    Args:
        model: PyTorch model
        e: Error margin
        t: t-statistic
        p: Probability

    Returns:
        Sample size n for entire network
    """
    # Total population: sum over all layers, all bits, SA0+SA1
    N_total = 0
    for name, module in model.named_modules():
        if hasattr(module, "weight") and module.weight is not None:
            N_total += module.weight.data.numel() * 32 * 2

    n = sample_size_eq1(N_total, e, t, p)
    return n


def compute_layer_wise_sample_sizes(
    model: torch.nn.Module, e: float = 0.01, t: float = 2.576, p: float = 0.5
) -> Dict[str, int]:
    """
    Compute layer-wise sample sizes using Eq.(1).

    Args:
        model: PyTorch model
        e: Error margin
        t: t-statistic
        p: Probability

    Returns:
        Dict mapping layer_name -> sample size n
    """
    layer_samples = {}

    for name, module in model.named_modules():
        if hasattr(module, "weight") and module.weight is not None:
            # Population for this layer: num_weights × 32 bits × 2 (SA0+SA1)
            N_layer = module.weight.data.numel() * 32 * 2
            n_layer = sample_size_eq1(N_layer, e, t, p)
            layer_samples[name] = n_layer

    return layer_samples


def compute_data_unaware_sample_sizes(
    model: torch.nn.Module, e: float = 0.01, t: float = 2.576, p: float = 0.5
) -> Dict[str, int]:
    """
    Compute data-unaware sample sizes using Eq.(3) with p=0.5.

    Args:
        model: PyTorch model
        e: Error margin
        t: t-statistic
        p: Probability (0.5 for data-unaware)

    Returns:
        Dict mapping layer_name -> total sample size n for that layer
    """
    layer_samples = {}

    for name, module in model.named_modules():
        if hasattr(module, "weight") and module.weight is not None:
            num_weights = module.weight.data.numel()

            # For each of 32 bits
            n_layer_total = 0
            for bit_i in range(32):
                # Population N(i,l) for bit i in layer l: num_weights × 2 (SA0+SA1)
                N_il = num_weights * 2
                n_il = sample_size_eq1(N_il, e, t, p)
                n_layer_total += n_il

            layer_samples[name] = n_layer_total

    return layer_samples


def compute_data_aware_sample_sizes(
    model: torch.nn.Module, e: float = 0.01, t: float = 2.576
) -> Dict[str, int]:
    """
    Compute data-aware sample sizes using Eq.(3) with p(i) from weights.

    Args:
        model: PyTorch model
        e: Error margin
        t: t-statistic

    Returns:
        Dict mapping layer_name -> total sample size n for that layer
    """
    layer_samples = {}

    # Compute bit criticality for all layers
    criticality = compute_model_bit_criticality(model)

    for name, module in model.named_modules():
        if hasattr(module, "weight") and module.weight is not None:
            num_weights = module.weight.data.numel()
            p_i = criticality[name]  # Array of p[32]

            # For each of 32 bits
            n_layer_total = 0
            for bit_i in range(32):
                # Population N(i,l) for bit i in layer l: num_weights × 2 (SA0+SA1)
                N_il = num_weights * 2
                n_il = sample_size_eq1(N_il, e, t, p_i[bit_i])
                n_layer_total += n_il

            layer_samples[name] = n_layer_total

    return layer_samples


def make_table1(model: torch.nn.Module, output_path: str = "./table1.csv"):
    """
    Generate Table I: ResNet-20 per-layer parameters and sample sizes.

    Columns:
    - Layer
    - #Parameters
    - N (exhaustive population)
    - n_network_wise
    - n_layer_wise
    - n_data_unaware
    - n_data_aware

    Args:
        model: ResNet-20 model
        output_path: Path to save CSV
    """
    print("Generating Table I (ResNet-20 per-layer statistics)...")

    # Get configuration
    config = get_sfi_config(confidence=0.99, error_margin=0.01)
    e = config["e"]
    t = config["t"]

    # Get base layer statistics
    df = get_layer_statistics(model)

    # Compute network-wise (same for all layers, but distribute proportionally)
    n_network_total = compute_network_wise_sample_size(model, e, t, 0.5)

    # Distribute network-wise samples proportionally by layer population
    total_N = df["N_exhaustive"].sum()
    df["n_network_wise"] = (df["N_exhaustive"] / total_N * n_network_total).astype(int)

    # Compute layer-wise
    layer_wise_samples = compute_layer_wise_sample_sizes(model, e, t, 0.5)
    df["n_layer_wise"] = df["layer"].map(layer_wise_samples)

    # Compute data-unaware
    data_unaware_samples = compute_data_unaware_sample_sizes(model, e, t, 0.5)
    df["n_data_unaware"] = df["layer"].map(data_unaware_samples)

    # Compute data-aware
    print("Computing data-aware bit criticality...")
    data_aware_samples = compute_data_aware_sample_sizes(model, e, t)
    df["n_data_aware"] = df["layer"].map(data_aware_samples)

    # Add totals row
    totals = {
        "layer": "TOTAL",
        "num_params": df["num_params"].sum(),
        "N_exhaustive": df["N_exhaustive"].sum(),
        "n_network_wise": df["n_network_wise"].sum(),
        "n_layer_wise": df["n_layer_wise"].sum(),
        "n_data_unaware": df["n_data_unaware"].sum(),
        "n_data_aware": df["n_data_aware"].sum(),
    }
    df = pd.concat([df, pd.DataFrame([totals])], ignore_index=True)

    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Table I saved to {output_path}")

    # Print summary
    print("\nTable I Summary:")
    print(f"Total Parameters: {totals['num_params']:,}")
    print(f"Total N (exhaustive): {totals['N_exhaustive']:,}")
    print(
        f"Network-wise n: {totals['n_network_wise']:,} ({totals['n_network_wise']/totals['N_exhaustive']*100:.2f}%)"
    )
    print(
        f"Layer-wise n: {totals['n_layer_wise']:,} ({totals['n_layer_wise']/totals['N_exhaustive']*100:.2f}%)"
    )
    print(
        f"Data-unaware n: {totals['n_data_unaware']:,} ({totals['n_data_unaware']/totals['N_exhaustive']*100:.2f}%)"
    )
    print(
        f"Data-aware n: {totals['n_data_aware']:,} ({totals['n_data_aware']/totals['N_exhaustive']*100:.2f}%)"
    )

    return df


def make_table2(model: torch.nn.Module, output_path: str = "./table2.csv"):
    """
    Generate Table II: Model totals (can be used for any model).

    Columns:
    - Model
    - #Parameters
    - N (exhaustive)
    - n_network_wise
    - n_layer_wise
    - n_data_unaware
    - n_data_aware

    Args:
        model: PyTorch model
        output_path: Path to save CSV
    """
    # Determine model name from path
    model_name = "Model"
    if "resnet" in output_path.lower():
        model_name = "ResNet-20"
    elif "mobilenet" in output_path.lower():
        model_name = "MobileNetV2"

    print(f"\nGenerating Table II ({model_name} totals)...")

    # Get configuration
    config = get_sfi_config(confidence=0.99, error_margin=0.01)
    e = config["e"]
    t = config["t"]

    # Get base statistics
    df = get_layer_statistics(model)

    # Compute totals
    total_params = df["num_params"].sum()
    total_N = df["N_exhaustive"].sum()

    # Compute sample sizes
    n_network_wise = compute_network_wise_sample_size(model, e, t, 0.5)

    layer_wise_samples = compute_layer_wise_sample_sizes(model, e, t, 0.5)
    n_layer_wise = sum(layer_wise_samples.values())

    data_unaware_samples = compute_data_unaware_sample_sizes(model, e, t, 0.5)
    n_data_unaware = sum(data_unaware_samples.values())

    print("Computing data-aware bit criticality...")
    data_aware_samples = compute_data_aware_sample_sizes(model, e, t)
    n_data_aware = sum(data_aware_samples.values())

    # Create table
    table = pd.DataFrame(
        [
            {
                "model": model_name,
                "num_params": total_params,
                "N_exhaustive": total_N,
                "n_network_wise": n_network_wise,
                "n_layer_wise": n_layer_wise,
                "n_data_unaware": n_data_unaware,
                "n_data_aware": n_data_aware,
            }
        ]
    )

    # Save to CSV
    table.to_csv(output_path, index=False)
    print(f"Table II saved to {output_path}")

    # Print summary
    print("\nTable II Summary:")
    print(f"Total Parameters: {total_params:,}")
    print(f"Total N (exhaustive): {total_N:,}")
    print(f"Network-wise n: {n_network_wise:,} ({n_network_wise/total_N*100:.2f}%)")
    print(f"Layer-wise n: {n_layer_wise:,} ({n_layer_wise/total_N*100:.2f}%)")
    print(f"Data-unaware n: {n_data_unaware:,} ({n_data_unaware/total_N*100:.2f}%)")
    print(f"Data-aware n: {n_data_aware:,} ({n_data_aware/total_N*100:.2f}%)")

    return table


def make_table3(
    model: torch.nn.Module,
    results_dir: str = "./results",
    output_path: str = "./table3.csv",
):
    """
    Generate Table III: Comparison of approaches.

    Columns:
    - Approach
    - Total injected faults (n)
    - % of exhaustive (n/N)
    - Average error margin
    - Reduction vs network-wise

    Args:
        model: PyTorch model
        results_dir: Directory containing experiment results
        output_path: Path to save CSV
    """
    print("\nGenerating Table III (Comparison of approaches)...")

    # Get configuration
    config = get_sfi_config(confidence=0.99, error_margin=0.01)
    e = config["e"]
    t = config["t"]

    # Get total N
    df_stats = get_layer_statistics(model)
    total_N = df_stats["N_exhaustive"].sum()

    # Compute sample sizes
    n_network_wise = compute_network_wise_sample_size(model, e, t, 0.5)

    layer_wise_samples = compute_layer_wise_sample_sizes(model, e, t, 0.5)
    n_layer_wise = sum(layer_wise_samples.values())

    data_unaware_samples = compute_data_unaware_sample_sizes(model, e, t, 0.5)
    n_data_unaware = sum(data_unaware_samples.values())

    print("Computing data-aware bit criticality...")
    data_aware_samples = compute_data_aware_sample_sizes(model, e, t)
    n_data_aware = sum(data_aware_samples.values())

    # Compute average error margins
    # For network-wise: e is the target error margin
    # For others, need to compute weighted average based on layer populations

    # Simplified: use target error margin e for all
    # (In practice, different layers/bits may have different error margins)
    avg_error_network = e
    avg_error_layer = e
    avg_error_unaware = e
    avg_error_aware = e

    # Create comparison table
    approaches = ["Network-wise", "Layer-wise", "Data-unaware", "Data-aware"]
    n_values = [n_network_wise, n_layer_wise, n_data_unaware, n_data_aware]

    table = []
    for approach, n in zip(approaches, n_values):
        pct_exhaustive = n / total_N * 100
        reduction_vs_network = (
            (1 - n / n_network_wise) * 100 if n_network_wise > 0 else 0
        )

        table.append(
            {
                "approach": approach,
                "n_total": n,
                "pct_exhaustive": pct_exhaustive,
                "avg_error_margin": e,
                "reduction_vs_network_wise": reduction_vs_network,
            }
        )

    df = pd.DataFrame(table)

    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Table III saved to {output_path}")

    # Print summary
    print("\nTable III Summary:")
    for _, row in df.iterrows():
        print(
            f"{row['approach']:20s}: n={row['n_total']:8,} ({row['pct_exhaustive']:5.2f}%), "
            f"e={row['avg_error_margin']:.4f}, "
            f"reduction={row['reduction_vs_network_wise']:5.1f}%"
        )

    return df


def generate_all_tables(
    resnet20_model: torch.nn.Module = None,
    mobilenet_model: torch.nn.Module = None,
    output_dir: str = "./tables",
):
    """
    Generate all three tables.

    Args:
        resnet20_model: ResNet-20 model (for Table I)
        mobilenet_model: MobileNetV2 model (for Table II)
        output_dir: Directory to save tables
    """
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("Generating Tables I, II, and III")
    print("=" * 60)

    # Table I: ResNet-20
    if resnet20_model is not None:
        table1_path = os.path.join(output_dir, "table1.csv")
        make_table1(resnet20_model, table1_path)

        # Also generate Table II format (totals) for ResNet-20
        table2_path = os.path.join(output_dir, "table2_resnet20.csv")
        make_table2(resnet20_model, table2_path)

        # Also generate Table III for ResNet-20
        table3_path = os.path.join(output_dir, "table3_resnet20.csv")
        make_table3(resnet20_model, output_path=table3_path)
    else:
        print("\nWarning: ResNet-20 model not provided, skipping Table I")

    # Table II: MobileNetV2
    if mobilenet_model is not None:
        table2_path = os.path.join(output_dir, "table2.csv")
        make_table2(mobilenet_model, table2_path)

        # Also generate Table III for MobileNetV2
        table3_path = os.path.join(output_dir, "table3_mobilenet.csv")
        make_table3(mobilenet_model, output_path=table3_path)
    else:
        print(
            "\nWarning: MobileNetV2 model not provided, skipping Table II (MobileNetV2)"
        )

    print("\n" + "=" * 60)
    print("All tables generated successfully!")
    print("=" * 60)


if __name__ == "__main__":
    """
    Example usage:
    python make_tables.py
    """
    import argparse

    parser = argparse.ArgumentParser(description="Generate Tables I, II, and III")

    parser.add_argument(
        "--resnet20-checkpoint",
        type=str,
        default="./resnet20-12fca82f.th",
        help="Path to ResNet-20 checkpoint",
    )

    parser.add_argument(
        "--mobilenet-checkpoint",
        type=str,
        default=None,
        help="Path to MobileNetV2 checkpoint",
    )

    parser.add_argument(
        "--output-dir", type=str, default="./tables", help="Directory to save tables"
    )

    parser.add_argument(
        "--device", type=str, default="cpu", help="Device to load models on"
    )

    args = parser.parse_args()

    # Load ResNet-20
    resnet20 = None
    if args.resnet20_checkpoint:
        try:
            from models import resnet20 as resnet20_fn

            resnet20 = resnet20_fn()
            if os.path.exists(args.resnet20_checkpoint):
                checkpoint = torch.load(
                    args.resnet20_checkpoint, map_location=args.device
                )
                if isinstance(checkpoint, dict):
                    if "model_state_dict" in checkpoint:
                        state_dict = checkpoint["model_state_dict"]
                    elif "state_dict" in checkpoint:
                        state_dict = checkpoint["state_dict"]
                    else:
                        state_dict = checkpoint
                else:
                    state_dict = checkpoint

                # Handle DataParallel 'module.' prefix
                new_state_dict = {}
                for k, v in state_dict.items():
                    name = k[7:] if k.startswith("module.") else k
                    new_state_dict[name] = v

                resnet20.load_state_dict(new_state_dict)
                print(f"Loaded ResNet-20 from {args.resnet20_checkpoint}")
            resnet20.eval()
        except Exception as e:
            print(f"Error loading ResNet-20: {e}")
            resnet20 = None

    # Load MobileNetV2
    mobilenet = None
    if args.mobilenet_checkpoint:
        try:
            from models import MobileNetV2

            mobilenet = MobileNetV2(output_size=10)
            if os.path.exists(args.mobilenet_checkpoint):
                checkpoint = torch.load(
                    args.mobilenet_checkpoint, map_location=args.device
                )
                if isinstance(checkpoint, dict):
                    if "model_state_dict" in checkpoint:
                        state_dict = checkpoint["model_state_dict"]
                    elif "state_dict" in checkpoint:
                        state_dict = checkpoint["state_dict"]
                    else:
                        state_dict = checkpoint
                else:
                    state_dict = checkpoint

                # Handle DataParallel 'module.' prefix
                new_state_dict = {}
                for k, v in state_dict.items():
                    name = k[7:] if k.startswith("module.") else k
                    new_state_dict[name] = v

                mobilenet.load_state_dict(new_state_dict)
                print(f"Loaded MobileNetV2 from {args.mobilenet_checkpoint}")
            mobilenet.eval()
        except Exception as e:
            print(f"Error loading MobileNetV2: {e}")
            mobilenet = None

    # Generate tables
    generate_all_tables(resnet20, mobilenet, args.output_dir)
