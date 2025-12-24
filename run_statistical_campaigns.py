"""
Run statistical fault injection campaigns to generate data for figures.

This runs ONLY statistical sampling (no exhaustive injection):
- Network-wise SFI
- Layer-wise SFI
- Data-unaware SFI
- Data-aware SFI

Generates results needed for Fig. 5, 6, and 7.
"""

import torch
import argparse
import os
from torch.utils.data import DataLoader
from torchvision import transforms, datasets

from run_experiments import FaultInjectionCampaign


def load_model(checkpoint_path: str, device: str = "cuda"):
    """Load ResNet-20 model."""
    try:
        from models import resnet20

        model = resnet20()
    except ImportError:
        print("Error: Could not import resnet20")
        raise

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)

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

        model.load_state_dict(new_state_dict)
        print(f"Loaded checkpoint from {checkpoint_path}")

    model.to(device)
    model.eval()
    return model


def get_cifar10_test_loader(batch_size: int = 128, data_dir: str = "./data"):
    """Create CIFAR-10 test data loader."""
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )

    test_dataset = datasets.CIFAR10(
        root=data_dir, train=False, download=False, transform=transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    print(f"CIFAR-10 test set: {len(test_dataset)} images")
    return test_loader


def run_quick_campaigns(
    model,
    test_loader,
    target_layer: str = "conv1",
    output_dir: str = "./results/quick",
    device: str = "cuda",
    error_margin: float = 0.01,
    confidence: float = 0.99,
):
    """
    Run quick statistical campaigns focused on one layer for Fig. 6.

    This is faster than full campaigns since it only analyzes one layer.
    """
    print("=" * 60)
    print(f"Running Quick Statistical Campaigns (layer: {target_layer})")
    print("=" * 60)

    runner = FaultInjectionCampaign(
        model=model,
        test_loader=test_loader,
        device=device,
        confidence=confidence,
        error_margin=error_margin,
    )

    # Run all 4 statistical approaches
    campaigns = ["network_wise", "layer_wise", "data_unaware", "data_aware"]

    for campaign_type in campaigns:
        print(f"\n{'='*60}")
        print(f"Campaign: {campaign_type}")
        print(f"{'='*60}")

        runner.run_campaign(
            campaign_type=campaign_type,
            layer_filter=target_layer,
        )

    # Save results
    runner.save_results(output_dir)

    return runner


def run_full_campaigns(
    model,
    test_loader,
    output_dir: str = "./results/full",
    device: str = "cuda",
    error_margin: float = 0.01,
    confidence: float = 0.99,
):
    """
    Run full statistical campaigns across all layers for Fig. 5 and 7.

    This analyzes all layers using statistical sampling.
    """
    print("=" * 60)
    print("Running Full Statistical Campaigns (all layers)")
    print("=" * 60)

    runner = FaultInjectionCampaign(
        model=model,
        test_loader=test_loader,
        device=device,
        confidence=confidence,
        error_margin=error_margin,
    )

    # Run all 4 statistical approaches
    campaigns = ["network_wise", "layer_wise", "data_unaware", "data_aware"]

    for campaign_type in campaigns:
        print(f"\n{'='*60}")
        print(f"Campaign: {campaign_type}")
        print(f"{'='*60}")

        runner.run_campaign(
            campaign_type=campaign_type,
            layer_filter=None,  # All layers
        )

    # Save results
    runner.save_results(output_dir)

    return runner


def main():
    parser = argparse.ArgumentParser(
        description="Run statistical FI campaigns for figure generation"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./resnet20-12fca82f.th",
        help="Path to model checkpoint",
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["quick", "full", "both"],
        default="quick",
        help="Campaign mode: quick (one layer), full (all layers), both",
    )

    parser.add_argument(
        "--layer", type=str, default="conv1", help="Target layer for quick mode"
    )

    parser.add_argument(
        "--error-margin",
        type=float,
        default=0.01,
        help="Error margin e for sample size (Eq.1/3). Higher e => fewer injected faults (default 0.01).",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.99,
        help="Confidence level for sampling (e.g., 0.99 -> t=2.576).",
    )

    parser.add_argument(
        "--batch-size", type=int, default=128, help="Batch size for evaluation"
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Directory containing CIFAR-10 data",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="./results",
        help="Base directory to save results",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Statistical Fault Injection Campaign Runner")
    print("=" * 60)
    print(f"Mode: {args.mode}")
    print(f"Device: {args.device}")
    print(f"Checkpoint: {args.checkpoint}")
    print("=" * 60)

    # Load model and data
    model = load_model(args.checkpoint, args.device)
    test_loader = get_cifar10_test_loader(args.batch_size, args.data_dir)

    # Run campaigns based on mode
    if args.mode in ["quick", "both"]:
        print("\n" + "=" * 60)
        print("QUICK MODE: Single layer statistical sampling")
        print(f"This generates data for Fig. 6 (layer: {args.layer})")
        print("=" * 60)

        run_quick_campaigns(
            model=model,
            test_loader=test_loader,
            target_layer=args.layer,
            error_margin=args.error_margin,
            confidence=args.confidence,
            output_dir=os.path.join(args.output_dir, "quick"),
            device=args.device,
        )

    if args.mode in ["full", "both"]:
        print("\n" + "=" * 60)
        print("FULL MODE: All layers statistical sampling")
        print("This generates data for Fig. 5 and Fig. 7")
        print("=" * 60)

        run_full_campaigns(
            model=model,
            test_loader=test_loader,
            error_margin=args.error_margin,
            confidence=args.confidence,
            output_dir=os.path.join(args.output_dir, "full"),
            device=args.device,
        )

    print("\n" + "=" * 60)
    print("Statistical campaigns completed!")
    print("You can now run plots.py to generate all figures")
    print("=" * 60)


if __name__ == "__main__":
    main()
