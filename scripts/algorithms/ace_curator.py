"""
Curator component for ACE Nutrition Analysis.

The Curator maintains and evolves the context playbook based on
Reflector insights, implementing a grow-and-refine mechanism to
prevent context bloat while maintaining comprehensive knowledge.
"""

import logging
import os
from pathlib import Path
from typing import List

from google import genai

from .ace_models import (
    ContextPlaybook,
    ReflectorInsight,
    PlaybookBullet,
    PlaybookUpdate
)


logger = logging.getLogger(__name__)

# Load prompt templates
PROMPTS_DIR = Path(__file__).parent / "prompts"
with open(PROMPTS_DIR / "curator_generate_bullets.md", 'r', encoding='utf-8') as f:
    CURATOR_GENERATE_BULLETS_TEMPLATE = f.read()
with open(PROMPTS_DIR / "curator_refine_bullets.md", 'r', encoding='utf-8') as f:
    CURATOR_REFINE_BULLETS_TEMPLATE = f.read()


class Curator:
    """
    Curator component that maintains and evolves the context playbook.
    
    The Curator implements a grow-and-refine mechanism that:
    - Adds new bullets based on Reflector insights
    - Tracks bullet usage and helpfulness metrics
    - Performs semantic de-duplication to prevent bloat
    - Maintains quality over quantity principle
    
    Attributes:
        client: Gemini API client for bullet generation and refinement.
        model_name: Name of the Gemini model to use.
        update_counter: Count of curator updates performed.
        refinement_frequency: How often to run de-duplication.
    """
    
    def __init__(
        self,
        client: genai.Client,
        model_name: str = "gemini-2.5-pro"
    ):
        """
        Initialize the Curator.
        
        Args:
            client: Initialized Gemini API client.
            model_name: Name of the Gemini model to use.
        """
        self.client = client
        self.model_name = model_name
        self.update_counter = 0
        self.refinement_frequency = int(
            os.getenv("REFINEMENT_FREQUENCY", "5")
        )
    
    def update_playbook(
        self,
        current_playbook: ContextPlaybook,
        insight: ReflectorInsight,
        epoch_num: int
    ) -> ContextPlaybook:
        """
        Update playbook with new bullets based on Reflector insights.
        
        Implements grow-and-refine mechanism:
        1. Generate new bullets using Gemini
        2. Add bullets with unique IDs and tracking metadata
        3. Increment update counter
        4. Check if refinement needed (every N updates)
        5. Return updated playbook
        
        Args:
            current_playbook: Current state of the playbook.
            insight: Reflector insights to incorporate.
            epoch_num: Current epoch number.
            
        Returns:
            Updated ContextPlaybook with new bullets and metadata.
        """
        try:
            # Log Curator input
            self._log_curator_input(current_playbook, insight)
            
            # Generate new bullets using Gemini
            update = self._generate_bullets(current_playbook, insight)
            
            # Add bullets to the appropriate section
            self._add_bullets_to_section(
                current_playbook,
                update.section,
                update.new_bullets,
                epoch_num
            )
            
            # Update metadata
            current_playbook.metadata['total_updates'] = (
                current_playbook.metadata.get('total_updates', 0) + 1
            )
            current_playbook.metadata['last_updated_epoch'] = epoch_num
            
            # Increment update counter
            self.update_counter += 1
            
            # Log Curator output
            self._log_curator_output(update)
            
            # Check if refinement is needed
            if self.update_counter % self.refinement_frequency == 0:
                logger.info("🔧 Running playbook refinement...")
                current_playbook = self._refine_playbook(current_playbook, epoch_num)
            
            return current_playbook
            
        except Exception as e:
            logger.error("Error in Curator update: %s", str(e))
            raise
    
    def _generate_bullets(
        self,
        current_playbook: ContextPlaybook,
        insight: ReflectorInsight
    ) -> PlaybookUpdate:
        """
        Use Gemini to generate new bullets based on insight.
        
        Args:
            current_playbook: Current playbook state.
            insight: Reflector insights to incorporate.
            
        Returns:
            PlaybookUpdate with new bullets and rationale.
        """
        section_name = insight.target_section
        section_bullets = getattr(current_playbook, section_name, [])
        
        # Build current section content
        current_content = ""
        if section_bullets:
            current_content = "\n".join([
                f"- [{bullet.bullet_id}] {bullet.content}"
                for bullet in section_bullets
            ])
        else:
            current_content = "No bullets yet."
        
        # Build prompt for bullet generation from template
        prompt = CURATOR_GENERATE_BULLETS_TEMPLATE.format(
            __section_name__=section_name,
            __current_content__=current_content,
            __error_patterns__=', '.join(insight.error_patterns),
            __root_causes__=', '.join(insight.root_causes),
            __recommendations__=', '.join(insight.recommendations),
            __priority__=insight.priority
        )

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": PlaybookUpdate,
            }
        )
        
        return response.parsed
    
    def _add_bullets_to_section(
        self,
        playbook: ContextPlaybook,
        section_name: str,
        bullet_contents: List[str],
        epoch_num: int
    ) -> None:
        """
        Add new bullets with unique IDs and initialize tracking metadata.
        
        Args:
            playbook: Playbook to update.
            section_name: Name of the section to update.
            bullet_contents: List of bullet content strings.
            epoch_num: Current epoch number.
        """
        # Map LLM section names to actual playbook section names
        section_mapping = {
            'strategies_and_hard_rules': 'strategies_and_hard_rules',
            'visual_cues': 'visual_cues', 
            'common_patterns': 'common_patterns',
            'failure_cases': 'failure_cases',
            'calibration_insights': 'calibration_insights',
            # Map common LLM suggestions to appropriate sections
            'Understanding Food and Nutrient Data': 'strategies_and_hard_rules',
            'Data Source Management': 'strategies_and_hard_rules',
            'Visual Analysis': 'visual_cues',
            'Pattern Recognition': 'common_patterns',
            'Error Prevention': 'failure_cases',
            'Calibration': 'calibration_insights'
        }
        
        # Get the actual section name
        actual_section_name = section_mapping.get(section_name, 'strategies_and_hard_rules')
        
        # Log the mapping
        if section_name != actual_section_name:
            logger.info("Mapped section '%s' to '%s'", section_name, actual_section_name)
        
        section_bullets = getattr(playbook, actual_section_name, [])
        
        # Generate unique IDs
        max_id = 0
        for bullet in section_bullets:
            try:
                # Extract numeric part from bullet_id
                # (e.g., "strategy-00015" -> 15)
                bullet_num = int(bullet.bullet_id.split('-')[-1])
                max_id = max(max_id, bullet_num)
            except (ValueError, IndexError):
                continue
        
        # Section prefixes for ID generation
        section_prefixes = {
            'strategies_and_hard_rules': 'strategy',
            'visual_cues': 'vision',
            'common_patterns': 'pattern',
            'failure_cases': 'failure',
            'calibration_insights': 'calibration'
        }
        
        prefix = section_prefixes.get(actual_section_name, 'bullet')
        
        # Add new bullets
        for i, content in enumerate(bullet_contents, 1):
            bullet_id = f"{prefix}-{max_id + i:05d}"
            
            new_bullet = PlaybookBullet(
                bullet_id=bullet_id,
                content=content,
                added_epoch=epoch_num,
                times_used=0,
                helpful_count=0,
                harmful_count=0,
                last_used_epoch=0
            )
            
            section_bullets.append(new_bullet)
            logger.info("Added bullet %s to %s", bullet_id, actual_section_name)
        
        # Update total bullets count
        playbook.metadata['total_bullets'] = (
            playbook.metadata.get('total_bullets', 0) + 
            len(bullet_contents)
        )
    
    def _refine_playbook(
        self,
        playbook: ContextPlaybook,
        epoch_num: int
    ) -> ContextPlaybook:
        """
        Remove redundant bullets using Gemini API for semantic comparison.
        
        Args:
            playbook: Playbook to refine.
            epoch_num: Current epoch number.
            
        Returns:
            Refined playbook with duplicates removed.
        """
        total_removed = 0
        
        # Process each section
        sections = [
            'strategies_and_hard_rules',
            'visual_cues', 
            'common_patterns',
            'failure_cases',
            'calibration_insights'
        ]
        
        for section_name in sections:
            section_bullets = getattr(playbook, section_name, [])
            
            # Skip sections with too few bullets
            if len(section_bullets) < 3:
                continue
            
            # Build bullets list for Gemini analysis
            bullets_list = []
            for bullet in section_bullets:
                bullets_list.append(
                    f"[{bullet.bullet_id}] {bullet.content} "
                    f"(used: {bullet.times_used}, "
                    f"helpful: {bullet.helpful_count}, "
                    f"harmful: {bullet.harmful_count})"
                )
            
            bullets_text = "\n".join(bullets_list)
            
            # Refinement prompt from template
            refinement_prompt = CURATOR_REFINE_BULLETS_TEMPLATE.format(
                __section_name__=section_name,
                __bullets_text__=bullets_text
            )

            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=refinement_prompt,
                    config={
                        "response_mime_type": "application/json",
                    }
                )
                
                # Parse the JSON response manually
                import json
                bullets_to_remove = json.loads(response.text)
                
                if bullets_to_remove:
                    # Remove identified duplicates
                    original_count = len(section_bullets)
                    section_bullets[:] = [
                        bullet for bullet in section_bullets 
                        if bullet.bullet_id not in bullets_to_remove
                    ]
                    removed_count = original_count - len(section_bullets)
                    total_removed += removed_count
                    
                    logger.info(
                        "🔧 Refinement: Removed %d redundant bullets from %s",
                        removed_count, section_name
                    )
                    
                    # Log removed bullets
                    for bullet_id in bullets_to_remove:
                        logger.info("  Removed: %s", bullet_id)
                
            except Exception as e:
                logger.warning(
                    "Failed to refine section %s: %s", section_name, str(e)
                )
                continue
        
        # Update metadata
        playbook.metadata['last_refinement_epoch'] = epoch_num
        playbook.metadata['bullets_removed'] = (
            playbook.metadata.get('bullets_removed', 0) + total_removed
        )
        playbook.metadata['total_bullets'] = (
            playbook.metadata.get('total_bullets', 0) - total_removed
        )
        
        if total_removed > 0:
            logger.info(
                "🔧 Refinement complete: Removed %d total bullets",
                total_removed
            )
        
        return playbook
    
    def _log_curator_input(
        self,
        current_playbook: ContextPlaybook,
        insight: ReflectorInsight
    ) -> None:
        """Log curator input to console and file."""
        section_name = insight.target_section
        section_bullets = getattr(current_playbook, section_name, [])
        
        # Log to console
        logger.info("🔍 CURATOR INPUT:")
        logger.info("  Target section: %s", section_name)
        logger.info("  Current bullets in section: %d", len(section_bullets))
        logger.info(
            "  Total playbook bullets: %d", 
            current_playbook.metadata.get('total_bullets', 0)
        )
        logger.info("  Insight priority: %s", insight.priority)
        logger.info(
            "  Error patterns: %s", ', '.join(insight.error_patterns)
        )
        
        # Save detailed input to file if epoch log directory is available
        if hasattr(self, 'current_epoch_log_dir') and self.current_epoch_log_dir:
            # Include batch number in filename if available
            batch_num = getattr(self, 'current_batch_num', '')
            batch_suffix = f"_batch_{batch_num}" if batch_num else ""
            input_log_path = (
                self.current_epoch_log_dir / 
                f"curator_input{batch_suffix}.txt"
            )
            with open(input_log_path, 'w', encoding='utf-8') as f:
                f.write("CURATOR INPUT\n")
                f.write("="*50 + "\n")
                f.write(f"Target section: {section_name}\n")
                f.write(f"Current bullets in section: {len(section_bullets)}\n")
                f.write(
                    f"Total playbook bullets: "
                    f"{current_playbook.metadata.get('total_bullets', 0)}\n"
                )
                f.write(f"Insight priority: {insight.priority}\n")
                f.write(f"Error patterns: {', '.join(insight.error_patterns)}\n")
                f.write(f"Root causes: {', '.join(insight.root_causes)}\n")
                f.write(f"Recommendations: {', '.join(insight.recommendations)}\n\n")
                f.write("CURRENT SECTION CONTENT:\n")
                if section_bullets:
                    for bullet in section_bullets:
                        f.write(f"- [{bullet.bullet_id}] {bullet.content}\n")
                else:
                    f.write("No bullets yet.\n")
    
    def _log_curator_output(self, update: PlaybookUpdate) -> None:
        """Log curator output to console and file."""
        # Log to console
        logger.info("📤 CURATOR OUTPUT:")
        logger.info("  New bullets: %d", len(update.new_bullets))
        logger.info("  Section: %s", update.section)
        logger.info("  Rationale: %s", update.rationale)
        for i, bullet in enumerate(update.new_bullets, 1):
            logger.info("    [%d] %s", i, bullet)
        
        # Save detailed output to file if epoch log directory is available
        if hasattr(self, 'current_epoch_log_dir') and self.current_epoch_log_dir:
            # Include batch number in filename if available
            batch_num = getattr(self, 'current_batch_num', '')
            batch_suffix = f"_batch_{batch_num}" if batch_num else ""
            output_log_path = (
                self.current_epoch_log_dir / 
                f"curator_output{batch_suffix}.txt"
            )
            with open(output_log_path, 'w', encoding='utf-8') as f:
                f.write("CURATOR OUTPUT\n")
                f.write("="*50 + "\n")
                f.write(f"New bullets: {len(update.new_bullets)}\n")
                f.write(f"Section: {update.section}\n")
                f.write(f"Rationale: {update.rationale}\n\n")
                f.write("NEW BULLETS:\n")
                for i, bullet in enumerate(update.new_bullets, 1):
                    f.write(f"  [{i}] {bullet}\n")
