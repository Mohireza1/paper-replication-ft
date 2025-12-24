#!/usr/bin/env python3
"""
Simple test script to verify fault injection and models are working correctly.
"""

import torch
import numpy as np
from models import resnet20, MobileNetV2
from fault_injection import (
    inject_stuck_at,
    generate_fault_campaign,
    get_population_size,
)
from utilities import compute_bit_criticality, sample_size_eq1


def test_models():
    """Test that models can be created and run forward pass."""
    print("=" * 60)
    print("Testing Models")
    print("=" * 60)

    # Test ResNet20
    print("\n1. Testing ResNet20...")
    model = resnet20()
    num_params = sum(p.numel() for p in model.parameters())
    print(f"   ✓ ResNet20 created with {num_params:,} parameters")

    # Test forward pass
    dummy_input = torch.randn(2, 3, 32, 32)
    output = model(dummy_input)
    assert output.shape == (2, 10), f"Expected shape (2, 10), got {output.shape}"
    print(
        f"   ✓ Forward pass successful: input {dummy_input.shape} -> output {output.shape}"
    )

    # Test MobileNetV2
    print("\n2. Testing MobileNetV2...")
    model_mobile = MobileNetV2(output_size=10)
    num_params_mobile = sum(p.numel() for p in model_mobile.parameters())
    print(f"   ✓ MobileNetV2 created with {num_params_mobile:,} parameters")

    output_mobile = model_mobile(dummy_input)
    assert output_mobile.shape == (
        2,
        10,
    ), f"Expected shape (2, 10), got {output_mobile.shape}"
    print(
        f"   ✓ Forward pass successful: input {dummy_input.shape} -> output {output_mobile.shape}"
    )

    return model


def test_fault_injection(model):
    """Test fault injection functionality."""
    print("\n" + "=" * 60)
    print("Testing Fault Injection")
    print("=" * 60)

    # Test population size calculation
    print("\n1. Testing population size calculation...")
    populations = get_population_size(model)
    total_faults = sum(populations.values())
    print(f"   ✓ Total possible faults: {total_faults:,}")
    print(f"   ✓ Number of layers with weights: {len(populations)}")

    # Test single fault injection
    print("\n2. Testing single fault injection...")
    # Get first layer with weights
    layer_name = list(populations.keys())[0]
    print(f"   - Target layer: {layer_name}")

    # Get weight shape
    parts = layer_name.split(".")
    module = model
    for part in parts:
        module = getattr(module, part)

    weight_shape = module.weight.data.shape
    print(f"   - Weight shape: {weight_shape}")

    # Store original weight
    weight_idx = tuple([0] * len(weight_shape))
    original_weight = module.weight.data[weight_idx].item()
    print(f"   - Original weight at {weight_idx}: {original_weight}")

    # Inject stuck-at-0 fault at bit 23 (exponent bit - more likely to cause change)
    inject_stuck_at(model, layer_name, weight_idx, bit_i=23, sa_val=0)
    faulty_weight_0 = module.weight.data[weight_idx].item()
    print(f"   - After SA0 at bit 23: {faulty_weight_0}")

    # Restore and inject stuck-at-1
    module.weight.data[weight_idx] = original_weight
    inject_stuck_at(model, layer_name, weight_idx, bit_i=23, sa_val=1)
    faulty_weight_1 = module.weight.data[weight_idx].item()
    print(f"   - After SA1 at bit 23: {faulty_weight_1}")

    # At least one should be different
    changed = (faulty_weight_0 != original_weight) or (
        faulty_weight_1 != original_weight
    )
    assert changed, "Fault injection didn't change weight!"
    print(f"   ✓ Fault injection successful (weight changed)")

    # Restore original weight for next tests
    module.weight.data[weight_idx] = original_weight


def test_sample_size_computation():
    """Test sample size computation."""
    print("\n" + "=" * 60)
    print("Testing Sample Size Computation")
    print("=" * 60)

    print("\n1. Testing Eq.(1) sample size calculation...")
    # Example: Network with 1M faults, 1% error, 99% confidence
    N = 1_000_000
    e = 0.01
    t = 2.576  # 99% confidence
    p = 0.5

    n = sample_size_eq1(N, e, t, p)
    print(f"   - Population: {N:,}")
    print(f"   - Error margin: {e*100}%")
    print(f"   - Confidence: 99%")
    print(f"   - Sample size needed: {n:,}")
    print(f"   - Reduction: {(1 - n/N)*100:.2f}%")
    assert n < N, "Sample size should be less than population!"
    print(f"   ✓ Sample size computation successful")


def test_bit_criticality(model):
    """Test bit criticality computation."""
    print("\n" + "=" * 60)
    print("Testing Bit Criticality Computation")
    print("=" * 60)

    print("\n1. Computing bit criticality for first layer...")
    # Get first layer
    layer_name = None
    for name, module in model.named_modules():
        if hasattr(module, "weight") and module.weight is not None:
            layer_name = name
            weights = module.weight.data
            break

    print(f"   - Layer: {layer_name}")
    print(f"   - Weight shape: {weights.shape}")
    print(f"   - Number of weights: {weights.numel():,}")

    p_i = compute_bit_criticality(weights)
    print(f"   - Bit criticality p(i) shape: {p_i.shape}")
    print(f"   - p(i) range: [{p_i.min():.4f}, {p_i.max():.4f}]")
    print(f"   - Mean p(i): {p_i.mean():.4f}")

    # Show criticality for a few bits
    print(f"\n   Bit criticality values:")
    print(f"   - Bit 0 (LSB): {p_i[0]:.4f}")
    print(f"   - Bit 23 (exponent MSB): {p_i[23]:.4f}")
    print(f"   - Bit 31 (sign bit): {p_i[31]:.4f}")

    assert len(p_i) == 32, "Should have criticality for all 32 bits"
    print(f"   ✓ Bit criticality computation successful")


def test_fault_campaign(model):
    """Test fault campaign generation."""
    print("\n" + "=" * 60)
    print("Testing Fault Campaign Generation")
    print("=" * 60)

    # Use small error margin and low confidence for faster test
    e = 0.05  # 5% error
    t = 1.96  # 95% confidence

    print("\n1. Testing network-wise campaign...")
    faults = generate_fault_campaign(model, "network_wise", e=e, t=t, p=0.5)
    print(f"   ✓ Generated {len(faults):,} network-wise faults")
    if len(faults) > 0:
        print(
            f"   - Sample fault: layer={faults[0]['layer']}, bit={faults[0]['bit']}, sa_val={faults[0]['sa_val']}"
        )

    print("\n2. Testing layer-wise campaign...")
    faults_layer = generate_fault_campaign(model, "layer_wise", e=e, t=t, p=0.5)
    print(f"   ✓ Generated {len(faults_layer):,} layer-wise faults")

    print("\n3. Testing data-unaware campaign...")
    faults_unaware = generate_fault_campaign(model, "data_unaware", e=e, t=t, p=0.5)
    print(f"   ✓ Generated {len(faults_unaware):,} data-unaware faults")

    print("\n4. Testing data-aware campaign (this may take a moment)...")
    faults_aware = generate_fault_campaign(model, "data_aware", e=e, t=t)
    print(f"   ✓ Generated {len(faults_aware):,} data-aware faults")

    print(f"\n   Campaign size comparison:")
    print(f"   - Network-wise:  {len(faults):,}")
    print(f"   - Layer-wise:    {len(faults_layer):,}")
    print(f"   - Data-unaware:  {len(faults_unaware):,}")
    print(f"   - Data-aware:    {len(faults_aware):,}")


def main():
    """Run all tests."""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 58 + "║")
    print("║" + "  Fault Injection Test Suite".center(58) + "║")
    print("║" + " " * 58 + "║")
    print("╚" + "=" * 58 + "╝")

    try:
        # Test models
        model = test_models()

        # Test fault injection
        test_fault_injection(model)

        # Test sample size computation
        test_sample_size_computation()

        # Test bit criticality
        test_bit_criticality(model)

        # Test fault campaigns
        test_fault_campaign(model)

        print("\n" + "=" * 60)
        print("✅ ALL TESTS PASSED!")
        print("=" * 60)
        print("\nThe reorganized code is working correctly.")
        print("All models and fault injection functionality verified.\n")

    except Exception as e:
        print("\n" + "=" * 60)
        print("❌ TEST FAILED!")
        print("=" * 60)
        print(f"\nError: {e}")
        import traceback

        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
