#!/usr/bin/env python3
"""
Baseline evaluation script for ResNet-20 and MobileNetV2 on CIFAR-10.
Evaluates test accuracy for both models without any fault injection.
"""

import torch
import torch.nn as nn
from cifar10 import Dataset
from models import MobileNetV2, resnet20


def evaluate_model(model, dataloader, device, model_name):
    """
    Evaluate a model on the test dataset.

    Args:
        model: The neural network model to evaluate
        dataloader: DataLoader for test data
        device: Device to run evaluation on (cpu/cuda)
        model_name: Name of the model for display

    Returns:
        accuracy: Test accuracy as a percentage
    """
    model.eval()
    model.to(device)

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    return accuracy


def main():
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("-" * 60)

    # Load CIFAR-10 test dataset
    print("Loading CIFAR-10 test dataset...")
    dataset = Dataset()
    dataloader = dataset.dataloader
    print(f"Test dataset size: {len(dataset.data)}")
    print("-" * 60)

    # Model 1: ResNet-20
    print("\n=== ResNet-20 Evaluation ===")
    resnet_model = resnet20()

    # Try to load pretrained weights
    try:
        state = torch.load("resnet20-12fca82f.th", map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        # Strip "module." prefix from DataParallel checkpoints
        new_state = {}
        for k, v in state.items():
            if k.startswith("module."):
                new_state[k[7:]] = v
            else:
                new_state[k] = v

        resnet_model.load_state_dict(new_state)
        print("✓ Loaded pretrained weights from resnet20-12fca82f.th")
    except FileNotFoundError:
        print("⚠ Warning: resnet20-12fca82f.th not found, using random initialization")
    except Exception as e:
        print(f"⚠ Warning: Could not load weights: {e}")

    # Count parameters
    resnet_params = sum(p.numel() for p in resnet_model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {resnet_params:,}")

    # Evaluate
    resnet_accuracy = evaluate_model(resnet_model, dataloader, device, "ResNet-20")
    print(f"Test Accuracy: {resnet_accuracy:.2f}%")
    print("-" * 60)

    # Model 2: MobileNetV2
    print("\n=== MobileNetV2 Evaluation ===")
    mobilenet_model = MobileNetV2(output_size=10, alpha=1)

    # Try to load pretrained weights if available
    try:
        state = torch.load("weights.pkl", map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        # Strip "module." prefix from DataParallel checkpoints
        new_state = {}
        for k, v in state.items():
            if k.startswith("module."):
                new_state[k[7:]] = v
            else:
                new_state[k] = v

        mobilenet_model.load_state_dict(new_state)
        print("✓ Loaded pretrained weights from weights.pkl")
    except FileNotFoundError:
        print("⚠ Warning: weights.pkl not found, using random initialization")
    except Exception as e:
        print(f"⚠ Warning: Could not load weights: {e}")

    # Count parameters
    mobilenet_params = sum(
        p.numel() for p in mobilenet_model.parameters() if p.requires_grad
    )
    print(f"Trainable parameters: {mobilenet_params:,}")

    # Evaluate
    mobilenet_accuracy = evaluate_model(
        mobilenet_model, dataloader, device, "MobileNetV2"
    )
    print(f"Test Accuracy: {mobilenet_accuracy:.2f}%")
    print("-" * 60)

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY - Baseline Test Accuracy (No Faults)")
    print("=" * 60)
    print(f"ResNet-20:    {resnet_accuracy:.2f}%")
    print(f"MobileNetV2:  {mobilenet_accuracy:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
