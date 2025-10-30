"""
Pydantic models for ACE Nutrition Analysis system.

This module defines the data structures used throughout the ACE
pipeline including nutrition predictions, evaluation metrics, insights,
and the context playbook structure.
"""

from typing import Dict, List, Union

from pydantic import BaseModel, Field


class NutritionAnalysis(BaseModel):
    """
    Structured output from Generator for nutrition estimation.
    
    Attributes:
        dish_components: List of identified food items in the dish.
        calories: Estimated calories in kcal.
        fat: Estimated fat content in grams.
        carb: Estimated carbohydrate content in grams.
        protein: Estimated protein content in grams.
        reasoning: Explanation of the estimation approach.
        context_playbook_items: List of playbook bullet IDs that significantly influenced the prediction.
    """
    dish_components: List[str] = Field(
        default_factory=list,
        description="Detected food items in the dish"
    )
    calories: float = Field(description="Estimated calories in kcal")
    fat: float = Field(description="Estimated fat in grams")
    carb: float = Field(description="Estimated carbohydrates in grams")
    protein: float = Field(description="Estimated protein in grams")
    reasoning: str = Field(
        description="Explanation of estimation approach"
    )
    context_playbook_items: List[str] = Field(
        default_factory=list,
        description="List of playbook bullet IDs that significantly influenced the prediction"
    )


class EvaluationMetrics(BaseModel):
    """
    Evaluation metrics comparing prediction to ground truth.
    
    Attributes:
        calories_mape: MAPE for calories prediction.
        fat_mape: MAPE for fat prediction.
        carb_mape: MAPE for carbohydrate prediction.
        protein_mape: MAPE for protein prediction.
        average_mape: Average MAPE across all nutrients.
    """
    calories_mape: float = Field(
        description="Mean Absolute Percentage Error for calories"
    )
    fat_mape: float = Field(
        description="Mean Absolute Percentage Error for fat"
    )
    carb_mape: float = Field(
        description="Mean Absolute Percentage Error for carbohydrates"
    )
    protein_mape: float = Field(
        description="Mean Absolute Percentage Error for protein"
    )
    average_mape: float = Field(
        description="Average MAPE across all nutrients"
    )


class TrajectoryRecord(BaseModel):
    """
    Complete record of a single prediction attempt.
    
    Attributes:
        dish_id: Unique identifier for the dish.
        prediction: The nutrition analysis prediction.
        ground_truth: Actual nutrition values.
        metrics: Evaluation metrics for this prediction.
        image_path: Path to the dish image.
    """
    dish_id: str = Field(description="Unique dish identifier")
    prediction: NutritionAnalysis = Field(
        description="Generated prediction"
    )
    ground_truth: Dict[str, float] = Field(
        description="Actual nutrition values"
    )
    metrics: EvaluationMetrics = Field(
        description="Evaluation metrics"
    )
    image_path: str = Field(description="Path to dish image")


class PlaybookBullet(BaseModel):
    """
    Single bullet point in the context playbook.
    
    Attributes:
        bullet_id: Unique identifier (e.g., 'vision-00001').
        content: The actual guidance or strategy text.
        added_epoch: Epoch when this bullet was added.
        times_used: How often Generator uses this bullet.
        helpful_count: Incremented when used in successful predictions.
        harmful_count: Incremented when used in failed predictions.
        last_used_epoch: Track recency of usage.
    """
    bullet_id: str = Field(description="Unique bullet identifier")
    content: str = Field(description="Guidance or strategy text")
    added_epoch: int = Field(description="Epoch when added")
    times_used: int = Field(
        default=0, description="How often this bullet was used"
    )
    helpful_count: int = Field(
        default=0, description="Times used in successful predictions"
    )
    harmful_count: int = Field(
        default=0, description="Times used in failed predictions"
    )
    last_used_epoch: int = Field(default=0, description="Last epoch when used")


class ContextPlaybook(BaseModel):
    """
    Structured context playbook that evolves over training.
    
    Attributes:
        strategies_and_hard_rules: Core strategies for estimation.
        visual_cues: Image analysis techniques.
        common_patterns: Learned patterns from training data.
        failure_cases: Documented mistakes to avoid.
        calibration_insights: Numeric adjustment strategies.
        metadata: Tracking information.
    """
    strategies_and_hard_rules: List[PlaybookBullet] = Field(
        default_factory=list,
        description="Core strategies for nutrition estimation"
    )
    visual_cues: List[PlaybookBullet] = Field(
        default_factory=list,
        description="Image analysis techniques"
    )
    common_patterns: List[PlaybookBullet] = Field(
        default_factory=list,
        description="Learned patterns from training"
    )
    failure_cases: List[PlaybookBullet] = Field(
        default_factory=list,
        description="Documented mistakes to avoid"
    )
    calibration_insights: List[PlaybookBullet] = Field(
        default_factory=list,
        description="Numeric adjustment strategies"
    )
    metadata: Dict[str, Union[str, int, float]] = Field(
        default_factory=dict,
        description="Tracking information"
    )


class ReflectorInsight(BaseModel):
    """
    Structured feedback from Reflector analysis.
    
    Attributes:
        error_patterns: Identified systematic errors.
        root_causes: Analysis of why errors occurred.
        recommendations: Specific actionable improvements.
        target_section: Which playbook section to update.
        priority: Importance level (high, medium, low).
    """
    error_patterns: List[str] = Field(
        description="Identified systematic errors"
    )
    root_causes: List[str] = Field(
        description="Why errors occurred"
    )
    recommendations: List[str] = Field(
        description="Specific actionable improvements"
    )
    target_section: str = Field(
        description="Which playbook section to update"
    )
    priority: str = Field(
        default="medium",
        description="Importance level"
    )


class PlaybookUpdate(BaseModel):
    """
    Output from Curator's LLM call for playbook updates.
    
    Attributes:
        new_bullets: List of bullet content strings to add.
        section: Target section name for updates.
        rationale: Explanation for the updates made.
    """
    new_bullets: List[str] = Field(
        description="List of bullet content strings"
    )
    section: str = Field(
        description="Target section name"
    )
    rationale: str = Field(
        description="Explanation for updates"
    )
