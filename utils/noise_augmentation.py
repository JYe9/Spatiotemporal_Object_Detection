"""
Gaussian noise augmentation utilities for spatiotemporal object detection.

This module provides functions to add Gaussian noise to images and datasets,
useful for robustness testing and data augmentation.
"""

import cv2
import numpy as np
from pathlib import Path
import os
from tqdm import tqdm


def add_gaussian_noise(img, sigma_min=2.5, sigma_max=10.0, p=0.5, mean=0.0):
    """
    Add Gaussian noise to an image.
    
    Args:
        img (np.ndarray): Input image (HxWxC), dtype uint8 or float32 in [0,255]
        sigma_min (float): Minimum standard deviation for noise
        sigma_max (float): Maximum standard deviation for noise
        p (float): Probability of adding noise (0.0 to 1.0)
        mean (float): Mean of the Gaussian noise
        
    Returns:
        np.ndarray: Image with added noise
    """
    if np.random.rand() > p:
        return img
    
    sigma = np.random.uniform(sigma_min, sigma_max)
    noise = np.random.normal(loc=mean, scale=sigma, size=img.shape)
    img_noisy = img.astype(np.float32) + noise
    img_noisy = np.clip(img_noisy, 0.0, 255.0)
    
    if img.dtype == np.uint8:
        return img_noisy.astype(np.uint8)
    return img_noisy


def add_gaussian_noise_to_dataset(input_dir, output_dir, sigma_min=2.5, sigma_max=10.0, 
                                 p=0.5, mean=0.0, copy_structure=True):
    """
    Add Gaussian noise to all images in a dataset directory.
    
    Args:
        input_dir (str): Path to input directory containing images
        output_dir (str): Path to output directory for noisy images
        sigma_min (float): Minimum standard deviation for noise
        sigma_max (float): Maximum standard deviation for noise
        p (float): Probability of adding noise (0.0 to 1.0)
        mean (float): Mean of the Gaussian noise
        copy_structure (bool): Whether to maintain directory structure
        
    Returns:
        int: Number of processed images
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Supported image formats
    supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    # Find all image files
    image_files = []
    for ext in supported_formats:
        image_files.extend(input_path.rglob(f"*{ext}"))
        image_files.extend(input_path.rglob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"No image files found in {input_dir}")
        return 0
    
    print(f"Found {len(image_files)} image files")
    print(f"Adding Gaussian noise with parameters:")
    print(f"  - Sigma range: [{sigma_min}, {sigma_max}]")
    print(f"  - Probability: {p}")
    print(f"  - Mean: {mean}")
    
    processed_count = 0
    
    # Process each image
    for img_path in tqdm(image_files, desc="Adding noise to images"):
        try:
            # Read image
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"Warning: Could not read image {img_path}")
                continue
            
            # Add noise
            img_noisy = add_gaussian_noise(img, sigma_min, sigma_max, p, mean)
            
            # Determine output path
            if copy_structure:
                # Maintain directory structure
                rel_path = img_path.relative_to(input_path)
                output_file = output_path / rel_path
                output_file.parent.mkdir(parents=True, exist_ok=True)
            else:
                # Flat structure
                output_file = output_path / img_path.name
            
            # Save noisy image
            cv2.imwrite(str(output_file), img_noisy)
            processed_count += 1
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    print(f"Successfully processed {processed_count} images")
    print(f"Noisy images saved to: {output_dir}")
    return processed_count


def create_noisy_validation_set(input_dir, output_dir, noise_levels=None):
    """
    Create multiple noisy versions of the validation set with different noise levels.
    
    Args:
        input_dir (str): Path to input validation images
        output_dir (str): Path to output directory
        noise_levels (list): List of tuples (sigma_min, sigma_max, p) for different noise levels
        
    Returns:
        dict: Dictionary mapping noise level names to output directories
    """
    if noise_levels is None:
        noise_levels = [
            ("light", 1.0, 3.0, 0.3),
            ("medium", 3.0, 6.0, 0.5),
            ("heavy", 6.0, 12.0, 0.7)
        ]
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    for level_name, sigma_min, sigma_max, p in noise_levels:
        level_output_dir = output_path / f"noise_{level_name}"
        
        print(f"\nCreating {level_name} noise level...")
        processed = add_gaussian_noise_to_dataset(
            input_dir=input_dir,
            output_dir=str(level_output_dir),
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            p=p,
            mean=0.0,
            copy_structure=True
        )
        
        results[level_name] = str(level_output_dir)
        print(f"Created {level_name} noise level with {processed} images")
    
    return results


if __name__ == "__main__":
    # Example usage
    input_dir = "/home/jye00001/fsdata/datasets/STVD_Gaussian/val/images"
    output_dir = "/home/jye00001/fsdata/datasets/STVD_Gaussian/val/images_noisy"
    
    # Add noise to validation dataset
    add_gaussian_noise_to_dataset(
        input_dir=input_dir,
        output_dir=output_dir,
        sigma_min=2.5,
        sigma_max=10.0,
        p=0.5,
        mean=0.0,
        copy_structure=True
    )
