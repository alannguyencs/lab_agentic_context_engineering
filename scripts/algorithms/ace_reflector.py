"""
Reflector component for ACE Nutrition Analysis.

The Reflector analyzes prediction trajectories, calculates evaluation
metrics, identifies error patterns, and generates actionable insights
for improving the context playbook.
"""

import logging
from pathlib import Path
from typing import List, Dict

from google import genai
from google.genai import types

from .ace_models import (
    TrajectoryRecord,
    EvaluationMetrics,
    ReflectorInsight,
    NutritionAnalysis,
    ContextPlaybook
)


logger = logging.getLogger(__name__)

# Load prompt template
PROMPTS_DIR = Path(__file__).parent / "prompts"
with open(PROMPTS_DIR / "reflector_prompt.md", 'r', encoding='utf-8') as f:
    REFLECTOR_PROMPT_TEMPLATE = f.read()


class Reflector:
    """
    Reflector component that analyzes predictions and extracts
    insights.
    
    The Reflector compares predictions to ground truth, calculates
    MAPE metrics, identifies systematic error patterns, and uses
    Gemini to generate actionable recommendations.
    
    Attributes:
        client: Gemini API client for insight generation.
        model_name: Name of the Gemini model to use.
    """
    
    def __init__(
        self,
        client: genai.Client,
        model_name: str = "gemini-2.5-pro"
    ):
        """
        Initialize the Reflector.
        
        Args:
            client: Initialized Gemini API client.
            model_name: Name of the Gemini model to use.
        """
        self.client = client
        self.model_name = model_name
    
    def calculate_mape(
        self,
        predicted: float,
        actual: float
    ) -> float:
        """
        Calculate Mean Absolute Percentage Error.
        
        Args:
            predicted: Predicted value.
            actual: Actual ground truth value.
            
        Returns:
            MAPE as a percentage. Returns 0 if actual is 0.
        """
        if actual == 0:
            return 0.0
        return abs((predicted - actual) / actual) * 100
    
    def calculate_pe(
        self,
        predicted: float,
        actual: float
    ) -> float:
        """
        Calculate signed Percentage Error (without absolute value).
        
        Args:
            predicted: Predicted value.
            actual: Actual ground truth value.
            
        Returns:
            Signed PE as a percentage. Returns 0 if actual is 0.
            Positive means overestimation, negative means underestimation.
        """
        if actual == 0:
            return 0.0
        return ((predicted - actual) / actual) * 100
    
    def evaluate_prediction(
        self,
        prediction: NutritionAnalysis,
        ground_truth: Dict[str, float]
    ) -> EvaluationMetrics:
        """
        Evaluate a single prediction against ground truth.
        
        Args:
            prediction: Predicted nutrition values.
            ground_truth: Actual nutrition values.
            
        Returns:
            EvaluationMetrics with MAPE for each nutrient.
        """
        calories_mape = self.calculate_mape(
            prediction.calories,
            ground_truth['calories']
        )
        fat_mape = self.calculate_mape(
            prediction.fat,
            ground_truth['fat']
        )
        carb_mape = self.calculate_mape(
            prediction.carb,
            ground_truth['carb']
        )
        protein_mape = self.calculate_mape(
            prediction.protein,
            ground_truth['protein']
        )
        
        average_mape = (
            calories_mape + fat_mape + carb_mape + protein_mape
        ) / 4
        
        return EvaluationMetrics(
            calories_mape=calories_mape,
            fat_mape=fat_mape,
            carb_mape=carb_mape,
            protein_mape=protein_mape,
            average_mape=average_mape
        )
    
    def _format_generator_output(
        self,
        trajectories: List[TrajectoryRecord],
        playbook: ContextPlaybook
    ) -> str:
        """
        Format generator predictions and reasoning for analysis.
        
        Args:
            trajectories: List of trajectory records.
            playbook: Current context playbook for expanding bullet IDs.
            
        Returns:
            Formatted text with predictions and reasoning.
        """
        lines = []
        lines.append("## Generator Predictions and Reasoning")
        
        for i, traj in enumerate(trajectories, 1):
            pred = traj.prediction
            gt = traj.ground_truth
            
            lines.append(f"\n### Sample {i}: {traj.dish_id}")
            lines.append("**Predicted Values:**")
            
            # Calculate percentage errors
            cal_pe = self.calculate_pe(pred.calories, gt['calories'])
            fat_pe = self.calculate_pe(pred.fat, gt['fat'])
            carb_pe = self.calculate_pe(pred.carb, gt['carb'])
            protein_pe = self.calculate_pe(pred.protein, gt['protein'])
            
            lines.append(
                f"- Calories: {pred.calories:.1f} kcal "
                f"(actual: {gt['calories']:.1f}, "
                f"error: {cal_pe:+.1f}%)"
            )
            lines.append(
                f"- Fat: {pred.fat:.1f} g "
                f"(actual: {gt['fat']:.1f}, "
                f"error: {fat_pe:+.1f}%)"
            )
            lines.append(
                f"- Carbohydrates: {pred.carb:.1f} g "
                f"(actual: {gt['carb']:.1f}, "
                f"error: {carb_pe:+.1f}%)"
            )
            lines.append(
                f"- Protein: {pred.protein:.1f} g "
                f"(actual: {gt['protein']:.1f}, "
                f"error: {protein_pe:+.1f}%)"
            )
            lines.append(
                "**Components:** " + ', '.join(pred.dish_components)
            )
            
            # Expand context playbook items to show ID + content
            if pred.context_playbook_items:
                items_with_content = []
                for item_id in pred.context_playbook_items:
                    content = self._get_bullet_content(playbook, item_id)
                    if content:
                        items_with_content.append(f"{item_id}: {content}")
                lines.append("**Context Playbook Items Used:**")
                for item in items_with_content:
                    lines.append(f"  - {item}")
            else:
                lines.append("**Context Playbook Items Used:** None")
            
            lines.append(f"**Reasoning:** {pred.reasoning}")
        
        return "\n".join(lines)
    
    def _get_bullet_content(
        self,
        playbook: ContextPlaybook,
        bullet_id: str
    ) -> str:
        """
        Find and return bullet content by ID across all playbook sections.
        
        Args:
            playbook: Current context playbook.
            bullet_id: ID of the bullet to find.
            
        Returns:
            Content of the bullet if found, empty string otherwise.
        """
        sections = [
            playbook.strategies_and_hard_rules,
            playbook.visual_cues,
            playbook.common_patterns,
            playbook.failure_cases,
            playbook.calibration_insights
        ]
        for section in sections:
            for bullet in section:
                if bullet.bullet_id == bullet_id:
                    return bullet.content
        return ""
    
    def _format_ground_truth(
        self,
        trajectories: List[TrajectoryRecord]
    ) -> str:
        """
        Format ground truth values for analysis.
        
        Args:
            trajectories: List of trajectory records.
            
        Returns:
            Formatted text with ground truth values.
        """
        lines = []
        lines.append("## Ground Truth Values")
        
        for i, traj in enumerate(trajectories, 1):
            gt = traj.ground_truth
            lines.append(f"\n### Sample {i}: {traj.dish_id}")
            lines.append("**Actual Values:**")
            lines.append(f"- Calories: {gt['calories']:.1f} kcal")
            lines.append(f"- Fat: {gt['fat']:.1f} g")
            lines.append(f"- Carbohydrates: {gt['carb']:.1f} g")
            lines.append(f"- Protein: {gt['protein']:.1f} g")
        
        return "\n".join(lines)
    
    def analyze_trajectories(
        self,
        trajectories: List[TrajectoryRecord],
        image_paths: List[str],
        playbook: ContextPlaybook
    ) -> ReflectorInsight:
        """
        Analyze trajectories and generate actionable insights.
        
        Args:
            trajectories: List of trajectory records from an epoch.
            image_paths: List of image paths corresponding to trajectories.
            
        Returns:
            ReflectorInsight with error patterns and recommendations.
        """
        try:
            # Log Reflector input
            logger.info("🔍 REFLECTOR INPUT:")
            logger.info("  Trajectories: %d samples", len(trajectories))
            avg_mape = sum(t.metrics.average_mape for t in trajectories) / len(trajectories)
            logger.info("  Average MAPE: %.1f%%", avg_mape)
            
            # Format generator output and ground truth
            generator_output = self._format_generator_output(trajectories, playbook)
            ground_truth = self._format_ground_truth(trajectories)
            
            # Format the complete prompt with placeholders replaced
            prompt = REFLECTOR_PROMPT_TEMPLATE.format(
                generator_output=generator_output,
                ground_truth=ground_truth
            )
            
            # Save the complete prompt to input file
            if hasattr(self, 'current_epoch_log_dir') and self.current_epoch_log_dir:
                # Include batch number in filename if available
                batch_num = getattr(self, 'current_batch_num', '')
                batch_suffix = f"_batch_{batch_num}" if batch_num else ""
                input_log_path = self.current_epoch_log_dir / f"reflector_input{batch_suffix}.txt"
                with open(input_log_path, 'w', encoding='utf-8') as f:
                    f.write("REFLECTOR INPUT - COMPLETE PROMPT SENT TO GEMINI\n")
                    f.write("="*50 + "\n\n")
                    f.write(prompt)
            
            # Use Gemini to analyze patterns with images
            # (prompt already formatted above)
            
            # Prepare contents for API call with images
            contents = [prompt]
            for image_path in image_paths:
                with open(image_path, 'rb') as f:
                    image_bytes = f.read()
                contents.append(genai.types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/jpeg"
                ))
            
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": ReflectorInsight,
                }
            )
            
            insight: ReflectorInsight = response.parsed
            
            # Log Reflector output
            logger.info("📤 REFLECTOR OUTPUT:")
            logger.info("  Target section: %s", insight.target_section)
            logger.info("  Priority: %s", insight.priority)
            logger.info("  Error patterns: %d", len(insight.error_patterns))
            for i, pattern in enumerate(insight.error_patterns, 1):
                logger.info("    [%d] %s", i, pattern)
            logger.info("  Root causes: %d", len(insight.root_causes))
            for i, cause in enumerate(insight.root_causes, 1):
                logger.info("    [%d] %s", i, cause)
            logger.info("  Recommendations: %d", len(insight.recommendations))
            for i, rec in enumerate(insight.recommendations, 1):
                logger.info("    [%d] %s", i, rec)
            
            # Save detailed output to file if epoch log directory is available
            if hasattr(self, 'current_epoch_log_dir') and self.current_epoch_log_dir:
                # Include batch number in filename if available
                batch_num = getattr(self, 'current_batch_num', '')
                batch_suffix = f"_batch_{batch_num}" if batch_num else ""
                output_log_path = self.current_epoch_log_dir / f"reflector_output{batch_suffix}.txt"
                with open(output_log_path, 'w', encoding='utf-8') as f:
                    f.write("REFLECTOR OUTPUT\n")
                    f.write("="*50 + "\n")
                    f.write(f"Target section: {insight.target_section}\n")
                    f.write(f"Priority: {insight.priority}\n")
                    f.write(f"Error patterns: {len(insight.error_patterns)}\n")
                    for i, pattern in enumerate(insight.error_patterns, 1):
                        f.write(f"  [{i}] {pattern}\n")
                    f.write(f"Root causes: {len(insight.root_causes)}\n")
                    for i, cause in enumerate(insight.root_causes, 1):
                        f.write(f"  [{i}] {cause}\n")
                    f.write(f"Recommendations: {len(insight.recommendations)}\n")
                    for i, rec in enumerate(insight.recommendations, 1):
                        f.write(f"  [{i}] {rec}\n")
            
            logger.info(
                "Generated insight targeting section: %s",
                insight.target_section
            )
            
            return insight
            
        except Exception as e:
            logger.error("Failed to analyze trajectories: %s", e)
            # Return a default insight
            return ReflectorInsight(
                error_patterns=["Analysis failed"],
                root_causes=["Error in reflection process"],
                recommendations=["Review system logs"],
                target_section="strategies_and_hard_rules",
                priority="low"
            )
