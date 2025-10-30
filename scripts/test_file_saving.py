#!/usr/bin/env python3
"""
Test script to verify file saving works correctly.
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

def test_file_saving():
    """Test that file saving works correctly."""
    print("🧪 Testing file saving functionality...")
    
    # Load environment variables
    load_dotenv()
    
    # Check for API key
    if not os.getenv('GEMINI_API_KEY'):
        print("❌ GEMINI_API_KEY environment variable not set!")
        return False
    
    # Initialize trainer
    trainer = CustomACETrainer()
    
    # Load dataset
    train_pool, test_dataset, excluded_dataset = trainer.load_dataset()
    
    print(f"✅ Dataset loaded: {len(train_pool)} train pool, {len(test_dataset)} test")
    print(f"✅ Output directory: {trainer.output_dir}")
    print(f"✅ Output directory exists: {trainer.output_dir.exists()}")
    
    # Test saving a simple file
    test_file = trainer.output_dir / "test_file_saving.json"
    test_data = {"test": "data", "timestamp": "2025-01-01"}
    
    import json
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Test file saved: {test_file}")
    print(f"✅ Test file exists: {test_file.exists()}")
    
    # Check what files are in the directory
    print(f"📁 Files in {trainer.output_dir}:")
    for file in trainer.output_dir.iterdir():
        print(f"  - {file.name}")
    
    return True

if __name__ == "__main__":
    success = test_file_saving()
    if success:
        print("\n✅ File saving test completed successfully!")
    else:
        print("\n❌ File saving test failed!")
        sys.exit(1)
