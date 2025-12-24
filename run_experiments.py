"""
Fault Injection Campaign Experiment Runner

Implements the complete FI evaluation pipeline:
1. Generate fault samples using 4 campaign types
2. Inject each fault and run inference on full test set
3. Classify faults as Critical or Non-critical
4. Compute statistics with error margins
5. Log all results for analysis

Replicates Fig. 6 and Table I from the paper.
"""

import torch
import numpy as np
import pandas as pd
import os
import json
from typing import Dict, List, Tuple
from tqdm import tqdm
from datetime import datetime

# Import local modules
from fault_injection import (
    inject_stuck_at,
    get_population_size,
    generate_fault_campaign,
)
from utilities import compute_confidence_interval, get_sfi_config
from utilities import compute_and_save_bit_criticality, load_bit_criticality


class FaultInjectionCampaign:
    """Run fault injection campaigns and collect results."""

    def __init__(
        self,
        model: torch.nn.Module,
        test_loader: torch.utils.data.DataLoader,
        device: str = "cuda",
        confidence: float = 0.99,
        error_margin: float = 0.01,
    ):
        """
        Initialize FI campaign runner.

        Args:
            model: PyTorch model
            test_loader: DataLoader for test set (CIFAR-10, 10k images)
            device: Device to run on
            confidence: Confidence level (default 99%)
            error_margin: Error margin (default 1%)
        """
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.confidence = confidence
        self.error_margin = error_margin

        # Get SFI configuration
        self.config = get_sfi_config(confidence, error_margin)

        # Precompute golden correctness mask
        self.golden_correct = self._compute_golden_correctness()

        # Initialize results storage
        self.fault_results = []
        self.sample_results = []

    def _compute_golden_correctness(self) -> np.ndarray:
        """
        Precompute golden (fault-free) correctness mask on test set.

        Returns:
            Boolean array of shape (num_test_images,) indicating correctness
        """
        self.model.eval()
        self.model.to(self.device)

        all_correct = []

        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                predictions = outputs.argmax(dim=1)
                correct = (predictions == labels).cpu().numpy()
                all_correct.extend(correct)

        return np.array(all_correct)

    def _evaluate_with_fault(self, fault: Dict) -> Tuple[bool, int, int]:
        """
        Inject fault, run inference, and determine if fault is critical.

        A fault is Critical if it causes at least one golden-correct image
        to become faulty-incorrect.

        Args:
            fault: Fault specification with keys:
                - layer: str
                - weight_idx: tuple
                - bit: int
                - sa_val: int

        Returns:
            Tuple of (is_critical, num_changed, num_correct_to_incorrect)
        """
        # Get original weight value for restoration
        parts = fault["layer"].split(".")
        module = self.model
        for part in parts:
            module = getattr(module, part)

        original_weight = module.weight.data[fault["weight_idx"]].item()

        # Inject fault
        inject_stuck_at(
            self.model,
            fault["layer"],
            fault["weight_idx"],
            fault["bit"],
            fault["sa_val"],
        )

        # Check if weight actually changed
        new_weight = module.weight.data[fault["weight_idx"]].item()
        weight_changed = original_weight != new_weight

        # Run inference on full test set with early stopping for critical detection
        self.model.eval()
        faulty_correct = []
        is_critical = False
        correct_to_incorrect_count = 0

        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(self.test_loader):
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                predictions = outputs.argmax(dim=1)
                correct = (predictions == labels).cpu().numpy()

                # Get golden correctness for this batch
                start_idx = batch_idx * self.test_loader.batch_size
                end_idx = start_idx + len(correct)
                batch_golden = self.golden_correct[start_idx:end_idx]

                # Count golden-correct becoming faulty-incorrect
                batch_critical = batch_golden & ~correct
                correct_to_incorrect_count += np.sum(batch_critical)

                # Mark as critical if we found at least one
                if not is_critical and np.any(batch_critical):
                    is_critical = True

                faulty_correct.extend(correct)

        faulty_correct = np.array(faulty_correct)

        # Restore original weight
        module.weight.data[fault["weight_idx"]] = original_weight

        # Calculate total changes
        total_changed = np.sum(self.golden_correct != faulty_correct)

        return is_critical, total_changed, correct_to_incorrect_count, weight_changed

    def run_campaign(
        self, campaign_type: str, layer_filter: str = None
    ) -> pd.DataFrame:
        """
        Run fault injection campaign.

        Args:
            campaign_type: One of ['network_wise', 'layer_wise', 'data_unaware', 'data_aware']
            layer_filter: Optional layer name to filter results (for Fig. 6 analysis)

        Returns:
            DataFrame with per-fault results
        """
        print(f"\n{'='*60}")
        print(f"Running {campaign_type} campaign")
        print(
            f"Configuration: e={self.config['e']}, confidence={self.config['confidence']}"
        )
        print(f"{'='*60}\n")

        # Generate fault list using statistical sampling (ONE sample)
        faults = generate_fault_campaign(
            self.model,
            campaign_type,
            e=self.error_margin,
            t=self.config["t"],
            p=0.5,
        )

        print(f"Total faults to inject: {len(faults)}")

        # Filter to specific layer if requested
        if layer_filter:
            faults = [f for f in faults if f["layer"] == layer_filter]
            print(f"Filtered to layer '{layer_filter}': {len(faults)} faults")

        # Inject each fault and evaluate
        critical_count = 0

        for fault_idx, fault in enumerate(tqdm(faults, desc="Injecting faults")):
            # Evaluate fault
            is_critical, total_changed, correct_to_incorrect, weight_changed = (
                self._evaluate_with_fault(fault)
            )

            if is_critical:
                critical_count += 1

            # Log fault result
            fault_result = {
                "campaign_type": campaign_type,
                "fault_idx": fault_idx,
                "layer": fault["layer"],
                "weight_idx": str(fault["weight_idx"]),
                "bit": fault["bit"],
                "sa_val": fault["sa_val"],
                "weight_changed": weight_changed,
                "is_critical": is_critical,
                "total_changed": total_changed,
                "correct_to_incorrect": correct_to_incorrect,
            }
            self.fault_results.append(fault_result)

        # Compute statistics
        n_total = len(faults)
        n_critical = critical_count

        p_hat, ci_lower, ci_upper = compute_confidence_interval(
            n_critical, n_total, self.confidence
        )

        error_margin = (ci_upper - ci_lower) / 2

        # Log campaign result
        sample_result = {
            "campaign_type": campaign_type,
            "layer": layer_filter if layer_filter else "all",
            "n_total": n_total,
            "n_critical": n_critical,
            "p_hat": p_hat,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "error_margin": error_margin,
        }
        self.sample_results.append(sample_result)

        print(
            f"Results: {n_critical}/{n_total} critical ({p_hat:.2%} ± {error_margin:.2%})"
        )

        return pd.DataFrame(self.fault_results)

    def save_results(self, output_dir: str = "./results"):
        """
        Save all results to disk.

        Args:
            output_dir: Directory to save results
        """
        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save fault-level results
        fault_df = pd.DataFrame(self.fault_results)
        fault_df.to_csv(
            os.path.join(output_dir, f"fault_results_{timestamp}.csv"), index=False
        )

        # Save sample-level results
        sample_df = pd.DataFrame(self.sample_results)
        sample_df.to_csv(
            os.path.join(output_dir, f"sample_results_{timestamp}.csv"), index=False
        )

        # Save configuration
        config = {
            "confidence": self.confidence,
            "error_margin": self.error_margin,
            "t_statistic": self.config["t"],
            "num_test_images": len(self.golden_correct),
            "golden_accuracy": self.golden_correct.mean(),
        }

        with open(os.path.join(output_dir, f"config_{timestamp}.json"), "w") as f:
            json.dump(config, f, indent=2)

        print(f"\nResults saved to {output_dir}/")
        print(f"  - fault_results_{timestamp}.csv")
        print(f"  - sample_results_{timestamp}.csv")
        print(f"  - config_{timestamp}.json")


def replicate_figure6(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    layer_name: str = "conv0",
    output_dir: str = "./results/fig6",
    device: str = "cuda",
):
    """
    Replicate Figure 6 from the paper.

    For ResNet-20 layer 0, run each SFI approach using the statistical
    sample size n computed from Equations 1 or 3.

    Args:
        model: PyTorch model (ResNet-20)
        test_loader: CIFAR-10 test loader
        layer_name: Layer to analyze (default 'conv0' for layer 0)
        output_dir: Directory to save results
        device: Device to run on
    """
    print("=" * 60)
    print("Replicating Figure 6: Layer-wise fault criticality analysis")
    print(f"Layer: {layer_name}")
    print("=" * 60)

    # Initialize campaign runner
    runner = FaultInjectionCampaign(
        model=model,
        test_loader=test_loader,
        device=device,
        confidence=0.99,
        error_margin=0.01,
    )

    # Run all 4 campaign types
    campaign_types = ["network_wise", "layer_wise", "data_unaware", "data_aware"]

    for campaign_type in campaign_types:
        runner.run_campaign(campaign_type=campaign_type, layer_filter=layer_name)

    # Save results
    runner.save_results(output_dir)

    # Print summary
    sample_df = pd.DataFrame(runner.sample_results)
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)

    for campaign_type in campaign_types:
        subset = sample_df[sample_df["campaign_type"] == campaign_type]
        print(f"\n{campaign_type}:")
        print(f"  p_hat: {subset['p_hat'].mean():.4f}")
        print(f"  Error margin: {subset['error_margin'].mean():.4f}")
        print(f"  Sample size: {subset['n_total'].mean():.0f}")


def run_full_layer_analysis(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    output_dir: str = "./results/full_analysis",
    device: str = "cuda",
):
    """
    Run full layer-by-layer analysis for all campaign types.

    Args:
        model: PyTorch model
        test_loader: Test data loader
        output_dir: Directory to save results
        device: Device to run on
    """
    print("=" * 60)
    print("Running Full Layer-by-Layer Analysis")
    print("=" * 60)

    # Get all layers with weights
    layer_names = []
    for name, module in model.named_modules():
        if hasattr(module, "weight") and module.weight is not None:
            layer_names.append(name)

    print(f"Found {len(layer_names)} layers with weights")

    # Initialize campaign runner
    runner = FaultInjectionCampaign(
        model=model,
        test_loader=test_loader,
        device=device,
        confidence=0.99,
        error_margin=0.01,
    )

    # Run campaigns
    campaign_types = ["network_wise", "layer_wise", "data_unaware", "data_aware"]

    for campaign_type in campaign_types:
        # For layer-wise analysis, run once and analyze per layer
        runner.run_campaign(
            campaign_type=campaign_type,
            layer_filter=None,  # Analyze all layers
        )

    # Save results
    runner.save_results(output_dir)
