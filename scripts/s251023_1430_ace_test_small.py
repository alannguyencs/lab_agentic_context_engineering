"""
Small test script for ACE Nutrition Analysis with rate limiting.

This script tests the system with a small subset of dishes to validate
the pipeline works correctly with rate limiting.
"""

import os
import sys
import json
import logging
from pathlib import Path

from google import genai

# Add algorithms package to path
sys.path.insert(0, str(Path(__file__).parent))

# noqa: E402 - imports must come after sys.path modification
from algorithms.ace_models import ContextPlaybook
from algorithms.ace_generator import Generator
from algorithms.ace_reflector import Reflector
from algorithms.ace_curator import Curator


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_small_dataset():
    """Test with a small subset of dishes."""
    # Get API key
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        logger.error("GEMINI_API_KEY environment variable not set")
        return False
    
    # Initialize components
    client = genai.Client(api_key=api_key)
    generator = Generator(client)
    reflector = Reflector(client)
    curator = Curator(client)
    
    # Load small subset of data
    data_dir = Path(__file__).parent.parent / "data" / "nutrition5k_samples"
    metadata_path = data_dir / "metadata.json"
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    # Take first 5 dishes for testing
    test_data = all_data[:5]
    logger.info("Testing with %d dishes", len(test_data))
    
    # Initialize empty playbook
    playbook = ContextPlaybook()
    
    # Test predictions
    trajectories = []
    for i, dish_data in enumerate(test_data, 1):
        dish_id = dish_data['dish']
        image_path = data_dir / dish_data['image']
        
        logger.info("[%d/%d] Testing %s...", i, len(test_data), dish_id)
        
        if not image_path.exists():
            logger.warning("Image not found: %s", image_path)
            continue
        
        # Generate prediction
        prediction = generator.predict(str(image_path), playbook)
        
        if prediction is None:
            logger.warning("Failed to generate prediction for %s", dish_id)
            continue
        
        # Calculate metrics
        ground_truth = {
            'calories': dish_data['calories'],
            'fat': dish_data['fat'],
            'carb': dish_data['carb'],
            'protein': dish_data['protein']
        }
        
        metrics = reflector.evaluate_prediction(prediction, ground_truth)
        
        logger.info(
            "  Avg MAPE: %.1f%% | Cal: %.1f%% | Fat: %.1f%% | "
            "Carb: %.1f%% | Protein: %.1f%%",
            metrics.average_mape,
            metrics.calories_mape,
            metrics.fat_mape,
            metrics.carb_mape,
            metrics.protein_mape
        )
        
        # Create trajectory record
        from algorithms.ace_models import TrajectoryRecord
        trajectory = TrajectoryRecord(
            dish_id=dish_id,
            prediction=prediction,
            ground_truth=ground_truth,
            metrics=metrics,
            image_path=str(image_path)
        )
        trajectories.append(trajectory)
    
    if not trajectories:
        logger.error("No successful predictions generated")
        return False
    
    # Test Reflector analysis
    logger.info("\nTesting Reflector analysis...")
    insight = reflector.analyze_trajectories(trajectories)
    logger.info("Generated insight: %s", insight.target_section)
    logger.info("Error patterns: %s", insight.error_patterns)
    
    # Test Curator update
    logger.info("\nTesting Curator update...")
    updated_playbook = curator.update_playbook(playbook, insight, 1)
    total_bullets = updated_playbook.metadata.get('total_bullets', 0)
    logger.info("Playbook now has %d bullets", total_bullets)
    
    # Save test results
    output_dir = data_dir
    test_results = {
        'test_dishes': len(test_data),
        'successful_predictions': len(trajectories),
        'avg_mape': sum(t.metrics.average_mape for t in trajectories) / len(trajectories),
        'playbook_bullets': total_bullets
    }
    
    results_path = output_dir / "test_results.json"
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(test_results, f, indent=2, ensure_ascii=False)
    
    logger.info("Test results saved to: %s", results_path)
    logger.info("Test completed successfully!")
    return True


if __name__ == "__main__":
    success = test_small_dataset()
    sys.exit(0 if success else 1)

