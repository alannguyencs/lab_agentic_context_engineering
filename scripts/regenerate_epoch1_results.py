#!/usr/bin/env python3
"""
Script to regenerate epoch 1 results with enhanced summary statistics.
"""

import json
import sys
from pathlib import Path
from typing import List, Dict

# Add algorithms package to path
sys.path.insert(0, str(Path(__file__).parent))

from algorithms.ace_models import TrajectoryRecord

def load_trajectory_from_json(data: Dict) -> TrajectoryRecord:
    """Convert JSON data back to TrajectoryRecord."""
    from algorithms.ace_models import NutritionAnalysis, EvaluationMetrics
    
    # Reconstruct NutritionAnalysis
    prediction = NutritionAnalysis(
        calories=data['predicted']['calories'],
        fat=data['predicted']['fat'],
        carb=data['predicted']['carb'],
        protein=data['predicted']['protein'],
        dish_components=data['dish_components'],
        reasoning=data['reasoning']
    )
    
    # Reconstruct ground truth
    ground_truth = {
        'calories': data['actual']['calories'],
        'fat': data['actual']['fat'],
        'carb': data['actual']['carb'],
        'protein': data['actual']['protein']
    }
    
    # Reconstruct EvaluationMetrics
    metrics = EvaluationMetrics(
        calories_mape=data['mape']['calories'],
        fat_mape=data['mape']['fat'],
        carb_mape=data['mape']['carb'],
        protein_mape=data['mape']['protein'],
        average_mape=data['mape']['average']
    )
    
    return TrajectoryRecord(
        dish_id=data['dish_id'],
        prediction=prediction,
        ground_truth=ground_truth,
        metrics=metrics,
        image_path=""
    )

def regenerate_results_with_enhanced_summary():
    """Regenerate the epoch 1 results with enhanced summary statistics."""
    
    # Load existing results
    results_path = Path(__file__).parent.parent / "data" / "nutrition5k_samples" / "results_per_image_epoch_1.json"
    
    with open(results_path, 'r', encoding='utf-8') as f:
        results_data = json.load(f)
    
    # Convert JSON data back to TrajectoryRecord objects
    train_trajectories = []
    test_trajectories = []
    
    for result in results_data['train_results']:
        train_trajectories.append(load_trajectory_from_json(result))
    
    for result in results_data['test_results']:
        test_trajectories.append(load_trajectory_from_json(result))
    
    # Calculate enhanced summary statistics
    if train_trajectories:
        train_cal_mape = sum(t.metrics.calories_mape for t in train_trajectories) / len(train_trajectories)
        train_fat_mape = sum(t.metrics.fat_mape for t in train_trajectories) / len(train_trajectories)
        train_carb_mape = sum(t.metrics.carb_mape for t in train_trajectories) / len(train_trajectories)
        train_protein_mape = sum(t.metrics.protein_mape for t in train_trajectories) / len(train_trajectories)
        
        results_data['summary']['train_nutrient_mape'] = {
            'calories': train_cal_mape,
            'fat': train_fat_mape,
            'carb': train_carb_mape,
            'protein': train_protein_mape
        }
    
    if test_trajectories:
        test_cal_mape = sum(t.metrics.calories_mape for t in test_trajectories) / len(test_trajectories)
        test_fat_mape = sum(t.metrics.fat_mape for t in test_trajectories) / len(test_trajectories)
        test_carb_mape = sum(t.metrics.carb_mape for t in test_trajectories) / len(test_trajectories)
        test_protein_mape = sum(t.metrics.protein_mape for t in test_trajectories) / len(test_trajectories)
        
        results_data['summary']['test_nutrient_mape'] = {
            'calories': test_cal_mape,
            'fat': test_fat_mape,
            'carb': test_carb_mape,
            'protein': test_protein_mape
        }
    
    # Save enhanced results
    enhanced_path = results_path.parent / "results_per_image_epoch_1_enhanced.json"
    with open(enhanced_path, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False)
    
    print(f"Enhanced results saved to: {enhanced_path}")
    
    # Print summary
    print("\n📊 ENHANCED EPOCH 1 SUMMARY:")
    print("="*50)
    
    if train_trajectories:
        print(f"TRAINING SET ({len(train_trajectories)} samples):")
        print(f"  Overall MAPE: {results_data['summary']['train_avg_mape']:.2f}%")
        print(f"  Calories MAPE: {results_data['summary']['train_nutrient_mape']['calories']:.2f}%")
        print(f"  Fat MAPE: {results_data['summary']['train_nutrient_mape']['fat']:.2f}%")
        print(f"  Carb MAPE: {results_data['summary']['train_nutrient_mape']['carb']:.2f}%")
        print(f"  Protein MAPE: {results_data['summary']['train_nutrient_mape']['protein']:.2f}%")
    
    if test_trajectories:
        print(f"\nTEST SET ({len(test_trajectories)} samples):")
        print(f"  Overall MAPE: {results_data['summary']['test_avg_mape']:.2f}%")
        print(f"  Calories MAPE: {results_data['summary']['test_nutrient_mape']['calories']:.2f}%")
        print(f"  Fat MAPE: {results_data['summary']['test_nutrient_mape']['fat']:.2f}%")
        print(f"  Carb MAPE: {results_data['summary']['test_nutrient_mape']['carb']:.2f}%")
        print(f"  Protein MAPE: {results_data['summary']['test_nutrient_mape']['protein']:.2f}%")
    
    print("\n✅ Enhanced summary statistics generated!")

if __name__ == "__main__":
    regenerate_results_with_enhanced_summary()

