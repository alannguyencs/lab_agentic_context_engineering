"""
Generator component for ACE Nutrition Analysis.

The Generator is responsible for analyzing dish images using Gemini
Vision API with the current context playbook to produce nutrition
estimates.
"""

import logging
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types

from .ace_models import NutritionAnalysis, ContextPlaybook
from .ace_rate_limiter import RateLimiter, RetryHandler


logger = logging.getLogger(__name__)

# Load prompt template
PROMPTS_DIR = Path(__file__).parent / "prompts"
with open(PROMPTS_DIR / "generator_prompt.md", 'r', encoding='utf-8') as f:
    GENERATOR_PROMPT_TEMPLATE = f.read()


class Generator:
    """
    Generator component that analyzes dish images for nutrition.
    
    The Generator uses Gemini Vision API with the current playbook
    context to estimate nutrition values from dish images.
    
    Attributes:
        client: Gemini API client.
        model_name: Name of the Gemini model to use.
    """
    
    def __init__(
        self,
        client: genai.Client,
        model_name: str = "gemini-2.5-pro"
    ):
        """
        Initialize the Generator.
        
        Args:
            client: Initialized Gemini API client.
            model_name: Name of the Gemini model to use.
        """
        self.client = client
        self.model_name = model_name
        self.rate_limiter = RateLimiter(max_requests=8, time_window=60)
        self.retry_handler = RetryHandler(max_retries=3)
        # Track which bullets were used in last prediction
        self.last_used_bullets = []
        # Counters for sequential file naming
        self.train_counter = 0
        self.test_counter = 0
        self.current_split = "train"
    
    def set_current_split(self, split: str):
        """
        Set current split (train/test) for logging.
        
        Args:
            split: Current split ("train" or "test").
        """
        self.current_split = split
    
    def _format_playbook_context(
        self,
        playbook: ContextPlaybook
    ) -> str:
        """
        Format playbook into a readable context string.
        
        Args:
            playbook: Current context playbook.
            
        Returns:
            Formatted playbook text for the prompt.
        """
        sections = []
        self.last_used_bullets = []  # Reset tracking for this prediction
        
        if playbook.strategies_and_hard_rules:
            sections.append("## Strategies and Hard Rules")
            for bullet in playbook.strategies_and_hard_rules:
                sections.append(
                    f"- [{bullet.bullet_id}] {bullet.content}"
                )
                self.last_used_bullets.append(bullet.bullet_id)
        
        if playbook.visual_cues:
            sections.append("\n## Visual Cues")
            for bullet in playbook.visual_cues:
                sections.append(
                    f"- [{bullet.bullet_id}] {bullet.content}"
                )
                self.last_used_bullets.append(bullet.bullet_id)
        
        if playbook.common_patterns:
            sections.append("\n## Common Patterns")
            for bullet in playbook.common_patterns:
                sections.append(
                    f"- [{bullet.bullet_id}] {bullet.content}"
                )
                self.last_used_bullets.append(bullet.bullet_id)
        
        if playbook.failure_cases:
            sections.append("\n## Failure Cases to Avoid")
            for bullet in playbook.failure_cases:
                sections.append(
                    f"- [{bullet.bullet_id}] {bullet.content}"
                )
                self.last_used_bullets.append(bullet.bullet_id)
        
        if playbook.calibration_insights:
            sections.append("\n## Calibration Insights")
            for bullet in playbook.calibration_insights:
                sections.append(
                    f"- [{bullet.bullet_id}] {bullet.content}"
                )
                self.last_used_bullets.append(bullet.bullet_id)
        
        if not sections:
            return (
                "No playbook context yet. Use your best judgment "
                "based on visual analysis."
            )
        
        return "\n".join(sections)
    
    def predict(
        self,
        image_path: str,
        playbook: ContextPlaybook
    ) -> Optional[NutritionAnalysis]:
        """
        Analyze a dish image and predict nutrition values.
        
        Args:
            image_path: Path to the dish image file.
            playbook: Current context playbook for guidance.
            
        Returns:
            NutritionAnalysis object with predictions, or None if
            prediction fails.
        """
        def _make_api_call():
            # Load image bytes
            with open(image_path, 'rb') as f:
                image_bytes = f.read()
            
            # Format playbook context
            playbook_text = self._format_playbook_context(playbook)
            
            # Construct prompt from template
            prompt = GENERATOR_PROMPT_TEMPLATE.format(
                playbook_text=playbook_text
            )
            
            # Log Generator input
            logger.info("🔍 GENERATOR INPUT:")
            logger.info("  Image: %s", image_path)
            logger.info(
                "  Playbook bullets: %d", 
                playbook.metadata.get('total_bullets', 0)
            )
            logger.info(
                "  Playbook sections: %s", 
                list(playbook.metadata.get('sections_updated', []))
            )
            logger.info("  Prompt length: %d chars", len(prompt))
            
            # Save detailed input to file if epoch log directory is available
            if (hasattr(self, 'current_epoch_log_dir') and 
                self.current_epoch_log_dir):
                # Use sequential counter for file naming
                if self.current_split == "train":
                    self.train_counter += 1
                    counter = self.train_counter
                else:
                    self.test_counter += 1
                    counter = self.test_counter
                
                input_log_path = (
                    self.current_epoch_log_dir / 
                    f"generator_input_{self.current_split}_{counter}.txt"
                )
                with open(input_log_path, 'w', encoding='utf-8') as f:
                    f.write(f"GENERATOR INPUT - {image_path}\n")
                    f.write("="*50 + "\n")
                    f.write(f"Image: {image_path}\n")
                    f.write(
                        f"Playbook bullets: "
                        f"{playbook.metadata.get('total_bullets', 0)}\n"
                    )
                    f.write(
                        f"Playbook sections: "
                        f"{list(playbook.metadata.get('sections_updated', []))}\n"
                    )
                    f.write(f"Prompt length: {len(prompt)} chars\n\n")
                    f.write("PROMPT:\n")
                    f.write(prompt)
            
            # Call Gemini API with structured output
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[
                    types.Part.from_bytes(
                        data=image_bytes,
                        mime_type='image/png'
                    ),
                    prompt
                ],
                config={
                    "response_mime_type": "application/json",
                    "response_schema": NutritionAnalysis,
                }
            )
            
            return response.parsed
        
        try:
            # Apply rate limiting
            self.rate_limiter.wait_if_needed()
            
            # Execute with retry logic
            prediction = self.retry_handler.execute_with_retry(_make_api_call)
            
            if prediction is None:
                logger.error("Failed to generate prediction for %s", image_path)
                return None
            
            # Log Generator output
            logger.info("📤 GENERATOR OUTPUT:")
            logger.info("  Calories: %.1f kcal", prediction.calories)
            logger.info("  Fat: %.1f g", prediction.fat)
            logger.info("  Carb: %.1f g", prediction.carb)
            logger.info("  Protein: %.1f g", prediction.protein)
            logger.info("  Components: %s", prediction.dish_components)
            logger.info("  Context playbook items: %s", prediction.context_playbook_items)
            reasoning_preview = (
                prediction.reasoning[:100] + "..." 
                if len(prediction.reasoning) > 100 
                else prediction.reasoning
            )
            logger.info("  Reasoning: %s", reasoning_preview)
            
            # Save detailed output to file if epoch log directory is available
            if hasattr(self, 'current_epoch_log_dir') and self.current_epoch_log_dir:
                # Use the same counter that was used for input
                if self.current_split == "train":
                    counter = self.train_counter
                else:
                    counter = self.test_counter
                
                output_log_path = (
                    self.current_epoch_log_dir / 
                    f"generator_output_{self.current_split}_{counter}.txt"
                )
                with open(output_log_path, 'w', encoding='utf-8') as f:
                    f.write(f"GENERATOR OUTPUT - {image_path}\n")
                    f.write("="*50 + "\n")
                    f.write(f"Calories: {prediction.calories} kcal\n")
                    f.write(f"Fat: {prediction.fat} g\n")
                    f.write(f"Carb: {prediction.carb} g\n")
                    f.write(f"Protein: {prediction.protein} g\n")
                    f.write(f"Components: {prediction.dish_components}\n")
                    f.write(f"Context playbook items: {prediction.context_playbook_items}\n")
                    f.write(f"Reasoning: {prediction.reasoning}\n")
            
            logger.info(
                "Generated prediction for %s: calories=%.1f",
                image_path,
                prediction.calories
            )
            
            return prediction
            
        except Exception as e:
            logger.error(
                "Failed to generate prediction for %s: %s",
                image_path,
                e
            )
            return None
    
    def update_bullet_usage(
        self,
        playbook: ContextPlaybook,
        prediction: NutritionAnalysis,
        prediction_success: bool,
        epoch_num: int
    ) -> None:
        """
        Update usage metrics for bullets used in last prediction.
        
        Args:
            playbook: Current playbook to update.
            prediction: The prediction that was made.
            prediction_success: Whether the prediction was successful.
            epoch_num: Current epoch number.
        """
        for bullet_id in prediction.context_playbook_items:
            bullet = self._find_bullet_by_id(playbook, bullet_id)
            if bullet:
                bullet.times_used += 1
                bullet.last_used_epoch = epoch_num
                if prediction_success:
                    bullet.helpful_count += 1
                else:
                    bullet.harmful_count += 1
    
    def _find_bullet_by_id(
        self,
        playbook: ContextPlaybook,
        bullet_id: str
    ) -> Optional[object]:
        """
        Find a bullet by its ID across all sections.
        
        Args:
            playbook: Playbook to search in.
            bullet_id: ID of the bullet to find.
            
        Returns:
            PlaybookBullet object if found, None otherwise.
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
                    return bullet
        
        return None
