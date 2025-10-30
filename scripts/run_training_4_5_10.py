#!/usr/bin/env python3
"""
Training script for ACE Nutrition Analysis with specific parameters:
- 4 images per epoch (training)
- 5 images for testing (fixed)
- 10 epochs total
"""

import os
import sys
from pathlib import Path

# Add the scripts directory to the path
sys.path.append(str(Path(__file__).parent))

# Set environment variables for this training run
os.environ['NUM_EPOCHS'] = '2'
os.environ['BATCH_SIZE'] = '1'  # Process one image at a time
os.environ['DEBUG_MODE'] = 'false'  # Use full dataset
os.environ['MAX_REQUESTS_PER_MINUTE'] = '8'  # Rate limiting
os.environ['SUCCESS_THRESHOLD_MAPE'] = '50.0'  # Success threshold
os.environ['REFINEMENT_FREQUENCY'] = '5'  # Refinement every 5 curator updates

# Import the custom training script
from custom_training_4_5_10 import main

if __name__ == "__main__":
    print("🚀 Starting ACE Nutrition Training")
    print("=" * 50)
    print("Configuration:")
    print(f"  - Training images per epoch: 4")
    print(f"  - Test images: 5 (fixed)")
    print(f"  - Total epochs: 10")
    print(f"  - Batch size: 1")
    print(f"  - Max requests/minute: 8")
    print(f"  - Success threshold MAPE: 50.0%")
    print(f"  - Refinement frequency: 5")
    print("=" * 50)
    
    try:
        main()
        print("\n✅ Training completed successfully!")
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        sys.exit(1)
