#!/usr/bin/env python3
"""
Apply Gaussian noise to training dataset images.
Matches the training augmentation parameters for consistent evaluation.
"""

from utils.noise_augmentation import add_gaussian_noise_to_dataset

if __name__ == "__main__":
    # Training dataset path
    input_dir = "/home/jye00001/fsdata/datasets/STVD_Gaussian/train/images"
    output_dir = "/home/jye00001/fsdata/datasets/STVD_Gaussian/train/images"
    
    # Noise parameters matching training hyperparameters
    # These match data/hyps/hyp.gaussian-noise.yaml
    sigma_min = 153.0  # 0.6 on normalized [0,1] scale
    sigma_max = 229.5  # 0.9 on normalized [0,1] scale (matching colleague's approach)
    probability = 1.0  # 100% - always apply noise
    mean = 0.0
    
    print("=" * 80)
    print("Applying Gaussian Noise to Training Images")
    print("=" * 80)
    print(f"Input directory:  {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Noise parameters:")
    print(f"  - Sigma range: [{sigma_min}, {sigma_max}]")
    print(f"  - Probability: {probability} (100% - always apply)")
    print(f"  - Mean: {mean}")
    print(f"  - Normalized equivalent: sigma ∈ [0.6, 0.9]")
    print("=" * 80)
    
    # Apply noise to all training images
    num_processed = add_gaussian_noise_to_dataset(
        input_dir=input_dir,
        output_dir=output_dir,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        p=probability,
        mean=mean,
        copy_structure=True
    )
    
    print("=" * 80)
    print(f"✓ Successfully processed {num_processed} training images")
    print(f"✓ Noisy images saved to: {output_dir}")
    print("=" * 80)

