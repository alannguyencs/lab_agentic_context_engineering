#!/usr/bin/env python3
"""
Test script to demonstrate the JSON output format for ACE nutrition analysis.
"""

import json
import sys
from pathlib import Path
from datetime import datetime

# Add algorithms package to path
sys.path.insert(0, str(Path(__file__).parent))

from algorithms.ace_models import (
    NutritionAnalysis,
    EvaluationMetrics,
    TrajectoryRecord
)

def create_sample_results():
    """Create sample results to demonstrate JSON format."""
    
    # Sample prediction
    prediction = NutritionAnalysis(
        calories=250.0,
        fat=12.5,
        carb=30.0,
        protein=15.0,
        dish_components=["chicken", "rice", "vegetables"],
        reasoning="This appears to be a chicken and rice dish with mixed vegetables. The portion size suggests moderate calories."
    )
    
    # Sample ground truth
    ground_truth = {
        'calories': 280.0,
        'fat': 10.0,
        'carb': 35.0,
        'protein': 18.0
    }
    
    # Sample metrics
    metrics = EvaluationMetrics(
        calories_mape=10.7,
        fat_mape=25.0,
        carb_mape=14.3,
        protein_mape=16.7,
        average_mape=16.7
    )
    
    # Sample trajectory
    trajectory = TrajectoryRecord(
        dish_id="dish_1234567890",
        prediction=prediction,
        ground_truth=ground_truth,
        metrics=metrics,
        image_path="/path/to/image.png"
    )
    
    # Create results data structure
    results_data = {
        'epoch': 1,
        'timestamp': datetime.now().isoformat(),
        'train_results': [],
        'test_results': [],
        'summary': {
            'train_samples': 1,
            'test_samples': 0,
            'train_avg_mape': 16.7,
            'test_avg_mape': 0.0
        }
    }
    
    # Add sample result
    result = {
        'dish_id': trajectory.dish_id,
        'split': 'train',
        'predicted': {
            'calories': trajectory.prediction.calories,
            'fat': trajectory.prediction.fat,
            'carb': trajectory.prediction.carb,
            'protein': trajectory.prediction.protein
        },
        'actual': {
            'calories': trajectory.ground_truth['calories'],
            'fat': trajectory.ground_truth['fat'],
            'carb': trajectory.ground_truth['carb'],
            'protein': trajectory.ground_truth['protein']
        },
        'mape': {
            'calories': trajectory.metrics.calories_mape,
            'fat': trajectory.metrics.fat_mape,
            'carb': trajectory.metrics.carb_mape,
            'protein': trajectory.metrics.protein_mape,
            'average': trajectory.metrics.average_mape
        },
        'dish_components': trajectory.prediction.dish_components,
        'reasoning': trajectory.prediction.reasoning
    }
    
    results_data['train_results'].append(result)
    
    return results_data

def main():
    """Main function to demonstrate JSON output."""
    print("Creating sample JSON output format...")
    
    # Create sample data
    sample_data = create_sample_results()
    
    # Save to file
    output_path = Path(__file__).parent.parent / "data" / "nutrition5k_samples" / "sample_results_format.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, indent=2, ensure_ascii=False)
    
    print(f"Sample JSON output saved to: {output_path}")
    print("\nJSON Structure:")
    print(json.dumps(sample_data, indent=2)[:500] + "...")
    
    print("\n✅ JSON format demonstration complete!")

if __name__ == "__main__":
    main()

