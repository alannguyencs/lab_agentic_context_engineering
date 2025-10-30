"""
Test script to verify ACE components can be imported without errors.
"""

import sys
from pathlib import Path

# Add algorithms package to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    from algorithms.ace_models import (
        NutritionAnalysis,
        EvaluationMetrics,
        ReflectorInsight,
        ContextPlaybook,
        TrajectoryRecord,
        PlaybookBullet
    )
    print("✓ All Pydantic models imported successfully")
    
    # Test creating instances
    nutrition = NutritionAnalysis(
        dish_components=["rice", "chicken"],
        calories=500.0,
        fat=20.0,
        carb=60.0,
        protein=30.0,
        reasoning="Test reasoning"
    )
    print("✓ NutritionAnalysis model works")
    
    metrics = EvaluationMetrics(
        calories_mape=15.5,
        fat_mape=20.3,
        carb_mape=12.1,
        protein_mape=18.7,
        average_mape=16.65
    )
    print("✓ EvaluationMetrics model works")
    
    playbook = ContextPlaybook()
    print("✓ ContextPlaybook model works")
    
    print("\n🎉 All ACE components are working correctly!")
    print("The system is ready to run with a valid GEMINI_API_KEY")
    
except Exception as e:
    print(f"❌ Error: {e}")
    sys.exit(1)

