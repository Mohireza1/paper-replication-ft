"""
Main entry point for fault injection experiments.

Usage:
    python main.py --experiment fig6 --model resnet20 --layer conv0
    python main.py --experiment full --model resnet20
"""

import torch
import argparse
import os
from torch.utils.data import DataLoader
from torchvision import transforms, datasets

# Import local modules
from run_experiments import (
    replicate_figure6,
    run_full_layer_analysis,
    FaultInjectionCampaign,
)
from utilities import compute_and_save_bit_criticality


def load_model(model_name: str, checkpoint_path: str, device: str = "cuda"):
    """
    Load pre-trained model.

    Args:
        model_name: Model architecture name
        checkpoint_path: Path to checkpoint file
        device: Device to load on

    Returns:
        Loaded model
    """
    if model_name == "resnet20":
        # Import ResNet20 from models.py
        try:
            from models import resnet20

            model = resnet20()
        except ImportError:
            print(
                "Error: Could not import resnet20. Make sure resent20.py defines resnet20()"
            )
            raise
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Load checkpoint
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)

        # Handle different checkpoint formats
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
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("Using randomly initialized model")

    model.to(device)
    model.eval()

    return model


def get_cifar10_test_loader(batch_size: int = 128, data_dir: str = "./data"):
    """
    Create CIFAR-10 test data loader.

    Args:
        batch_size: Batch size for evaluation
        data_dir: Directory containing CIFAR-10 data

    Returns:
        Test data loader
    """
    # CIFAR-10 normalization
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


def main():
    parser = argparse.ArgumentParser(description="Fault Injection Experiments")

    parser.add_argument(
        "--experiment",
        type=str,
        choices=["fig6", "full", "single"],
        default="fig6",
        help="Experiment type: fig6 (replicate Figure 6), full (all layers), single (single campaign)",
    )

    parser.add_argument(
        "--model", type=str, default="resnet20", help="Model architecture"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./resnet20-12fca82f.th",
        help="Path to model checkpoint",
    )

    parser.add_argument(
        "--layer",
        type=str,
        default="conv0",
        help="Layer to analyze (for fig6 experiment)",
    )

    parser.add_argument(
        "--campaign",
        type=str,
        choices=["network_wise", "layer_wise", "data_unaware", "data_aware"],
        default="data_aware",
        help="Campaign type (for single experiment)",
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
        "--output-dir", type=str, default="./results", help="Directory to save results"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on",
    )

    parser.add_argument(
        "--compute-bit-criticality",
        action="store_true",
        help="Compute and save bit criticality before running experiments",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Fault Injection Experiment Configuration")
    print("=" * 60)
    print(f"Experiment: {args.experiment}")
    print(f"Model: {args.model}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {args.device}")
    print(f"Output directory: {args.output_dir}")
    print("=" * 60)

    # Load model
    model = load_model(args.model, args.checkpoint, args.device)

    # Load test data
    test_loader = get_cifar10_test_loader(args.batch_size, args.data_dir)

    # Compute bit criticality if requested
    if args.compute_bit_criticality:
        print("\nComputing bit criticality...")
        compute_and_save_bit_criticality(
            model, args.model, save_dir=os.path.join(args.output_dir, "bit_criticality")
        )
        print("Bit criticality saved.")

    # Run experiment
    if args.experiment == "fig6":
        replicate_figure6(
            model=model,
            test_loader=test_loader,
            layer_name=args.layer,
            output_dir=os.path.join(args.output_dir, "fig6"),
            device=args.device,
        )

    elif args.experiment == "full":
        run_full_layer_analysis(
            model=model,
            test_loader=test_loader,
            output_dir=os.path.join(args.output_dir, "full_analysis"),
            device=args.device,
        )

    elif args.experiment == "single":
        runner = FaultInjectionCampaign(
            model=model,
            test_loader=test_loader,
            device=args.device,
            confidence=0.99,
            error_margin=0.01,
        )

        runner.run_campaign(
            campaign_type=args.campaign,
            layer_filter=args.layer if args.layer != "conv0" else None,
        )

        runner.save_results(os.path.join(args.output_dir, "single"))

    print("\nDone!")


if __name__ == "__main__":
    main()
