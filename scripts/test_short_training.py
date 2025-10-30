#!/usr/bin/env python3
"""
Test script to run a very short training session to verify file saving.
"""

import os
import sys
from pathlib import Path

# Add the scripts directory to the path
sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
from google import genai

# Import the custom training script
from custom_training_4_5_10 import CustomACETrainer

class TestACETrainer(CustomACETrainer):
    """Test version with minimal training."""
    
    def __init__(self):
        super().__init__()
        # Override for testing
        self.train_samples_per_epoch = 1  # Just 1 image
        self.test_samples = 1  # Just 1 test image
        self.num_epochs = 1  # Just 1 epoch
        
        print("🧪 Test ACE Trainer initialized:")
        print(f"  - Training samples per epoch: {self.train_samples_per_epoch}")
        print(f"  - Test samples: {self.test_samples}")
        print(f"  - Total epochs: {self.num_epochs}")

def main():
    """Run a minimal training test."""
    print("🧪 Starting minimal training test...")
    
    # Load environment variables
    load_dotenv()
    
    # Check for API key
    if not os.getenv('GEMINI_API_KEY'):
        print("❌ GEMINI_API_KEY environment variable not set!")
        return False
    
    try:
        # Run test training
        trainer = TestACETrainer()
        trainer.train()
        
        print("\n✅ Test training completed!")
        
        # Check what files were created
        print(f"\n📁 Files in {trainer.output_dir}:")
        for file in trainer.output_dir.iterdir():
            print(f"  - {file.name}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test training failed: {e}")
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)
