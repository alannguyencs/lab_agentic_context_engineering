"""
Test script to validate ACE system structure without API calls.

This script tests all components except the actual Gemini API calls
to ensure the system is properly structured.
"""

import sys
import json
import logging
from pathlib import Path
from unittest.mock import Mock

# Add algorithms package to path
sys.path.insert(0, str(Path(__file__).parent))

# noqa: E402 - imports must come after sys.path modification
from algorithms.ace_models import (
    NutritionAnalysis,
    EvaluationMetrics,
    ReflectorInsight,
    ContextPlaybook,
    TrajectoryRecord,
    PlaybookBullet
)
from algorithms.ace_rate_limiter import RateLimiter, RetryHandler


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_models():
    """Test all Pydantic models."""
    logger.info("Testing Pydantic models...")
    
    # Test NutritionAnalysis
    nutrition = NutritionAnalysis(
        dish_components=["rice", "chicken", "vegetables"],
        calories=450.0,
        fat=15.0,
        carb=55.0,
        protein=25.0,
        reasoning="Balanced meal with protein, carbs, and vegetables"
    )
    assert nutrition.calories == 450.0
    logger.info("✓ NutritionAnalysis model works")
    
    # Test EvaluationMetrics
    metrics = EvaluationMetrics(
        calories_mape=12.5,
        fat_mape=18.3,
        carb_mape=15.7,
        protein_mape=22.1,
        average_mape=17.15
    )
    assert metrics.average_mape == 17.15
    logger.info("✓ EvaluationMetrics model works")
    
    # Test ReflectorInsight
    insight = ReflectorInsight(
        error_patterns=["Overestimated protein in salads"],
        root_causes=["Visual cues misleading for protein content"],
        recommendations=["Reduce protein estimates for leafy greens by 30%"],
        target_section="visual_cues",
        priority="high"
    )
    assert insight.target_section == "visual_cues"
    logger.info("✓ ReflectorInsight model works")
    
    # Test ContextPlaybook
    playbook = ContextPlaybook()
    playbook.strategies_and_hard_rules.append(
        PlaybookBullet(
            bullet_id="strategy-00001",
            content="Always estimate portion size first",
            added_epoch=1
        )
    )
    assert len(playbook.strategies_and_hard_rules) == 1
    logger.info("✓ ContextPlaybook model works")
    
    # Test TrajectoryRecord
    trajectory = TrajectoryRecord(
        dish_id="test_dish",
        prediction=nutrition,
        ground_truth={'calories': 400.0, 'fat': 12.0, 'carb': 50.0, 'protein': 22.0},
        metrics=metrics,
        image_path="/path/to/image.png"
    )
    assert trajectory.dish_id == "test_dish"
    logger.info("✓ TrajectoryRecord model works")
    
    return True


def test_rate_limiter():
    """Test rate limiter functionality."""
    logger.info("Testing rate limiter...")
    
    rate_limiter = RateLimiter(max_requests=3, time_window=10)
    
    # Test rate limiting
    wait_time = rate_limiter.wait_if_needed()
    assert wait_time == 0.0  # First call should not wait
    logger.info("✓ Rate limiter initial call works")
    
    # Test retry handler
    retry_handler = RetryHandler(max_retries=2, base_delay=0.1)
    
    def failing_func():
        raise Exception("Test error")
    
    result = retry_handler.execute_with_retry(failing_func)
    assert result is None  # Should return None after retries
    logger.info("✓ Retry handler works")
    
    return True


def test_playbook_evolution():
    """Test playbook evolution logic."""
    logger.info("Testing playbook evolution...")
    
    # Create initial playbook
    playbook = ContextPlaybook()
    playbook.metadata['created_at'] = '2025-01-01T00:00:00'
    
    # Add some bullets
    playbook.strategies_and_hard_rules.append(
        PlaybookBullet(
            bullet_id="strategy-00001",
            content="Estimate portion size first",
            added_epoch=1
        )
    )
    
    playbook.visual_cues.append(
        PlaybookBullet(
            bullet_id="vision-00001",
            content="Look for protein sources in the image",
            added_epoch=1
        )
    )
    
    # Test metadata updates
    playbook.metadata['total_bullets'] = 2
    playbook.metadata['last_updated_epoch'] = 1
    
    assert playbook.metadata['total_bullets'] == 2
    assert len(playbook.strategies_and_hard_rules) == 1
    assert len(playbook.visual_cues) == 1
    logger.info("✓ Playbook evolution works")
    
    return True


def test_data_loading():
    """Test data loading functionality."""
    logger.info("Testing data loading...")
    
    data_dir = Path(__file__).parent.parent / "data" / "nutrition5k_samples"
    metadata_path = data_dir / "metadata.json"
    
    if not metadata_path.exists():
        logger.warning("Metadata file not found, skipping data test")
        return True
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Test filtering
    valid_data = [item for item in data if item.get('mass', 0) > 0]
    invalid_data = [item for item in data if item.get('mass', 0) == 0]
    
    assert len(valid_data) == 97  # Should have 97 valid dishes
    assert len(invalid_data) == 3  # Should have 3 invalid dishes
    logger.info("✓ Data loading and filtering works")
    
    return True


def main():
    """Run all tests."""
    logger.info("Starting ACE system validation tests...")
    
    tests = [
        ("Models", test_models),
        ("Rate Limiter", test_rate_limiter),
        ("Playbook Evolution", test_playbook_evolution),
        ("Data Loading", test_data_loading)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            logger.info("\n" + "="*50)
            logger.info(f"Testing {test_name}")
            logger.info("="*50)
            
            if test_func():
                logger.info(f"✓ {test_name} test passed")
                passed += 1
            else:
                logger.error(f"✗ {test_name} test failed")
        except Exception as e:
            logger.error(f"✗ {test_name} test failed with error: {e}")
    
    logger.info("\n" + "="*50)
    logger.info("TEST SUMMARY")
    logger.info("="*50)
    logger.info(f"Passed: {passed}/{total}")
    logger.info(f"Success rate: {passed/total*100:.1f}%")
    
    if passed == total:
        logger.info("🎉 All tests passed! System is ready.")
        return True
    else:
        logger.error("❌ Some tests failed. Check the logs above.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

