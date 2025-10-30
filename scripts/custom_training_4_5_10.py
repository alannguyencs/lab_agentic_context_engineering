#!/usr/bin/env python3
"""
Custom ACE Nutrition Analysis Training Script.
Configuration: 4 images per epoch, 5 test images, 10 epochs total.
"""

import os
import sys
import json
import logging
import random
import shutil
import time
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime

from dotenv import load_dotenv
from google import genai

# Add algorithms package to path
sys.path.insert(0, str(Path(__file__).parent))

# noqa: E402 - imports must come after sys.path modification
from algorithms.ace_models import (
    ContextPlaybook,
    TrajectoryRecord
)
from algorithms.ace_generator import Generator
from algorithms.ace_reflector import Reflector
from algorithms.ace_curator import Curator
from algorithms.ace_rate_limiter import RateLimiter


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def retry_with_backoff(func, max_retries=3, base_delay=1.0):
    """
    Retry a function with exponential backoff for API errors.
    
    Args:
        func: Function to retry.
        max_retries: Maximum number of retry attempts.
        base_delay: Base delay in seconds for exponential backoff.
        
    Returns:
        Function result or raises the last exception.
    """
    for attempt in range(max_retries + 1):
        try:
            return func()
        except Exception as e:
            error_str = str(e).lower()
            # Check if this is a retryable API error
            is_retryable = any(keyword in error_str for keyword in [
                '503', '429', 'service unavailable', 'overloaded', 
                'try again later', 'rate', 'quota', 'exhausted', 
                'too many requests', 'internal server error'
            ])
            
            if not is_retryable or attempt == max_retries:
                if is_retryable:
                    logger.error("Max retries exceeded for API call: %s", e)
                else:
                    logger.error("Non-retryable error: %s", e)
                raise
            
            delay = base_delay * (2 ** attempt)
            logger.warning(
                "API error (attempt %d/%d): %s. Retrying in %.1f seconds...",
                attempt + 1, max_retries + 1, e, delay
            )
            time.sleep(delay)


class CustomACETrainer:
    """
    Custom trainer for ACE Nutrition Analysis with specific parameters:
    - 10 images per epoch (training)
    - 10 images for testing (fixed)
    - 3 epochs total
    """
    
    def __init__(self):
        """Initialize the custom trainer."""
        self.data_dir = Path("data/nutrition5k_samples")
        self.output_dir = Path("data/nutrition5k_samples/training_logs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Custom parameters
        self.train_samples_per_epoch = 10
        self.test_samples = 10
        self.num_epochs = 3
        self.batch_size = 1
        
        # Initialize components
        self.generator = None
        self.reflector = None
        self.curator = None
        self.playbook = None
        
        # Training history
        self.training_history = []
        
        logger.info("Custom ACE Trainer initialized:")
        logger.info("  - Training samples per epoch: %d", self.train_samples_per_epoch)
        logger.info("  - Test samples: %d", self.test_samples)
        logger.info("  - Total epochs: %d", self.num_epochs)
        logger.info("  - Batch size: %d", self.batch_size)
    
    def load_dataset(self) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """
        Load and split dataset with custom parameters.
        
        Returns:
            Tuple of (train_pool, test_dataset, excluded_dataset).
        """
        metadata_path = self.data_dir / "metadata.json"
        
        with open(metadata_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        # Filter out dishes with mass=0 (invalid data)
        valid_dataset = [
            item for item in dataset
            if item.get('mass', 0) > 0
        ]
        
        # Set random seed for reproducible splits
        random.seed(42)
        random.shuffle(valid_dataset)
        
        # Custom split: 10 test (fixed), remaining for train pool
        test_dataset = valid_dataset[:self.test_samples]  # Fixed test samples
        train_pool = valid_dataset[self.test_samples:]  # Remaining for training
        excluded_dataset = []  # No excluded samples
        
        logger.info(
            "Dataset split: %d train pool, %d test (fixed), %d excluded (from %d total)",
            len(train_pool),
            len(test_dataset),
            len(excluded_dataset),
            len(valid_dataset)
        )
        
        # Save split information
        split_info = {
            'train_pool_dishes': [item['dish'] for item in train_pool],
            'test_dishes': [item['dish'] for item in test_dataset],
            'excluded_dishes': [item['dish'] for item in excluded_dataset],
            'split_date': datetime.now().isoformat(),
            'random_seed': 42,
            'train_pool_size': len(train_pool),
            'test_size': len(test_dataset),
            'samples_per_epoch': self.train_samples_per_epoch
        }
        
        split_path = self.output_dir / "custom_train_test_split.json"
        with open(split_path, 'w', encoding='utf-8') as f:
            json.dump(split_info, f, indent=2, ensure_ascii=False)
        
        return train_pool, test_dataset, excluded_dataset
    
    def cleanup_training_logs(self):
        """
        Remove existing training_logs folder to start fresh.
        """
        if self.output_dir.exists():
            logger.info("🧹 Cleaning up existing training logs...")
            shutil.rmtree(self.output_dir)
            logger.info("✅ Removed existing training_logs folder")
        
        # Recreate the directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("📁 Created fresh training_logs directory")
    
    def setup_epoch_logging(self, epoch_num: int):
        """
        Set up logging directories for the current epoch.
        
        Args:
            epoch_num: Current epoch number.
        """
        # Create epoch-specific directory
        epoch_dir = self.output_dir / f"epoch_{epoch_num}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        
        # Create component subdirectories
        generator_dir = epoch_dir / "generator"
        reflector_dir = epoch_dir / "reflector"
        curator_dir = epoch_dir / "curator"
        
        generator_dir.mkdir(exist_ok=True)
        reflector_dir.mkdir(exist_ok=True)
        curator_dir.mkdir(exist_ok=True)
        
        # Set current epoch log directory for components
        self.generator.current_epoch_log_dir = generator_dir
        self.reflector.current_epoch_log_dir = reflector_dir
        self.curator.current_epoch_log_dir = curator_dir
        
        # Reset generator counters for new epoch
        self.generator.train_counter = 0
        self.generator.test_counter = 0
        
        logger.info("Set up logging directories for epoch %d", epoch_num)
    
    def save_playbook_to_epoch_logs(self, epoch_num: int):
        """
        Save the current playbook to the epoch log directory.
        
        Args:
            epoch_num: Current epoch number.
        """
        epoch_dir = self.output_dir / f"epoch_{epoch_num}"
        playbook_path = epoch_dir / "playbook.json"
        
        # Debug: Log playbook structure before saving
        logger.info("Playbook structure before saving:")
        logger.info("  - strategies_and_hard_rules: %d bullets", len(self.playbook.strategies_and_hard_rules))
        logger.info("  - visual_cues: %d bullets", len(self.playbook.visual_cues))
        logger.info("  - common_patterns: %d bullets", len(self.playbook.common_patterns))
        logger.info("  - failure_cases: %d bullets", len(self.playbook.failure_cases))
        logger.info("  - calibration_insights: %d bullets", len(self.playbook.calibration_insights))
        
        with open(playbook_path, 'w', encoding='utf-8') as f:
            json.dump(self.playbook.model_dump(), f, indent=2, ensure_ascii=False)
        
        logger.info("Saved playbook to %s", playbook_path)
    
    def save_epoch_metrics(
        self,
        epoch_num: int,
        train_trajectories: List[TrajectoryRecord],
        test_trajectories: List[TrajectoryRecord]
    ):
        """
        Save per-sample percentage errors for the epoch.
        
        Summary section uses absolute percentage error (APE).
        Details section uses signed percentage error (PE).
        
        Args:
            epoch_num: Current epoch number.
            train_trajectories: Training trajectories.
            test_trajectories: Testing trajectories.
        """
        epoch_dir = self.output_dir / f"epoch_{epoch_num}"
        metrics_path = epoch_dir / "epoch_metrics.json"
        
        # Helper function to calculate signed PE
        def calculate_pe(predicted: float, actual: float) -> float:
            if actual == 0:
                return 0.0
            return ((predicted - actual) / actual) * 100
        
        # Calculate per-sample metrics for training (signed PE)
        train_samples = []
        for traj in train_trajectories:
            pred = traj.prediction
            gt = traj.ground_truth
            
            cal_pe = calculate_pe(pred.calories, gt['calories'])
            fat_pe = calculate_pe(pred.fat, gt['fat'])
            carb_pe = calculate_pe(pred.carb, gt['carb'])
            protein_pe = calculate_pe(pred.protein, gt['protein'])
            avg_pe = (cal_pe + fat_pe + carb_pe + protein_pe) / 4
            
            train_samples.append({
                "dish_id": traj.dish_id,
                "calories_pe": cal_pe,
                "fat_pe": fat_pe,
                "carb_pe": carb_pe,
                "protein_pe": protein_pe,
                "average_pe": avg_pe
            })
        
        # Calculate per-sample metrics for testing (signed PE)
        test_samples = []
        for traj in test_trajectories:
            pred = traj.prediction
            gt = traj.ground_truth
            
            cal_pe = calculate_pe(pred.calories, gt['calories'])
            fat_pe = calculate_pe(pred.fat, gt['fat'])
            carb_pe = calculate_pe(pred.carb, gt['carb'])
            protein_pe = calculate_pe(pred.protein, gt['protein'])
            avg_pe = (cal_pe + fat_pe + carb_pe + protein_pe) / 4
            
            test_samples.append({
                "dish_id": traj.dish_id,
                "calories_pe": cal_pe,
                "fat_pe": fat_pe,
                "carb_pe": carb_pe,
                "protein_pe": protein_pe,
                "average_pe": avg_pe
            })
        
        # Calculate averages for summary (APE from trajectory metrics)
        if train_trajectories:
            train_avg = {
                "calories_ape": (
                    sum(t.metrics.calories_mape for t in train_trajectories)
                    / len(train_trajectories)
                ),
                "fat_ape": (
                    sum(t.metrics.fat_mape for t in train_trajectories)
                    / len(train_trajectories)
                ),
                "carb_ape": (
                    sum(t.metrics.carb_mape for t in train_trajectories)
                    / len(train_trajectories)
                ),
                "protein_ape": (
                    sum(t.metrics.protein_mape for t in train_trajectories)
                    / len(train_trajectories)
                ),
                "average_ape": (
                    sum(t.metrics.average_mape for t in train_trajectories)
                    / len(train_trajectories)
                )
            }
        else:
            train_avg = {
                "calories_ape": 0,
                "fat_ape": 0,
                "carb_ape": 0,
                "protein_ape": 0,
                "average_ape": 0
            }
        
        if test_trajectories:
            test_avg = {
                "calories_ape": (
                    sum(t.metrics.calories_mape for t in test_trajectories)
                    / len(test_trajectories)
                ),
                "fat_ape": (
                    sum(t.metrics.fat_mape for t in test_trajectories)
                    / len(test_trajectories)
                ),
                "carb_ape": (
                    sum(t.metrics.carb_mape for t in test_trajectories)
                    / len(test_trajectories)
                ),
                "protein_ape": (
                    sum(t.metrics.protein_mape for t in test_trajectories)
                    / len(test_trajectories)
                ),
                "average_ape": (
                    sum(t.metrics.average_mape for t in test_trajectories)
                    / len(test_trajectories)
                )
            }
        else:
            test_avg = {
                "calories_ape": 0,
                "fat_ape": 0,
                "carb_ape": 0,
                "protein_ape": 0,
                "average_ape": 0
            }
        
        # Create metrics report with summary first, then details
        metrics_report = {
            "epoch": epoch_num,
            "summary": {
                "training_average": train_avg,
                "testing_average": test_avg
            },
            "details": {
                "training_samples": train_samples,
                "testing_samples": test_samples
            }
        }
        
        # Save to JSON
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics_report, f, indent=2, ensure_ascii=False)
        
        logger.info("Saved epoch metrics to %s", metrics_path)
    
    def run_epoch(
        self,
        train_pool: List[Dict],
        test_dataset: List[Dict],
        epoch_num: int
    ) -> Tuple[List[TrajectoryRecord], List[TrajectoryRecord]]:
        """
        Run one training epoch with custom parameters.
        
        Args:
            train_pool: Pool of training dish metadata to sample from.
            test_dataset: Fixed list of 5 test dish metadata.
            epoch_num: Current epoch number.
            
        Returns:
            Tuple of (train_trajectories, test_trajectories).
        """
        logger.info("\n%s", "="*60)
        logger.info("EPOCH %d", epoch_num)
        logger.info("%s\n", "="*60)
        
        # Randomly sample dishes from training pool each epoch
        random.seed(42 + epoch_num)  # Different seed each epoch
        train_dataset = random.sample(
            train_pool, self.train_samples_per_epoch
        )
        
        logger.info(
            "Randomly sampled %d dishes from %d training pool",
            len(train_dataset), len(train_pool)
        )
        
        # Process training set
        logger.info("Processing TRAIN set (%d dishes)...", len(train_dataset))
        train_trajectories = self._process_dataset(
            train_dataset, 
            "train", 
            epoch_num
        )
        
        # Process test set
        logger.info("Processing TEST set (%d dishes)...", len(test_dataset))
        test_trajectories = self._process_dataset(
            test_dataset, 
            "test", 
            epoch_num
        )
        
        return train_trajectories, test_trajectories
    
    def _process_dataset(
        self,
        dataset: List[Dict],
        split: str,
        epoch_num: int
    ) -> List[TrajectoryRecord]:
        """
        Process a dataset (train or test) and return trajectories.
        
        Args:
            dataset: List of dish metadata.
            split: Dataset split name ("train" or "test").
            epoch_num: Current epoch number.
            
        Returns:
            List of trajectory records.
        """
        trajectories = []
        
        # Set the current split for generator logging
        self.generator.set_current_split(split)
        
        for i, dish_data in enumerate(dataset):
            dish_id = dish_data['dish']
            # Find the actual image file (it has a different naming pattern)
            images_dir = self.data_dir / "images"
            image_files = list(images_dir.glob(f"{dish_id}_*.png"))
            
            if not image_files:
                logger.error("No image file found for dish %s", dish_id)
                continue
            
            image_path = image_files[0]  # Take the first match
            
            logger.info(
                "Processing %s sample %d/%d: %s",
                split.upper(), i+1, len(dataset), dish_id
            )
            
            # Generate prediction with retry logic
            try:
                prediction = retry_with_backoff(
                    lambda: self.generator.predict(str(image_path), self.playbook)
                )
            except Exception as e:
                logger.error("Failed to generate prediction for %s: %s", dish_id, e)
                continue
            
            if prediction is None:
                logger.error("Failed to generate prediction for %s", dish_id)
                continue
            
            # Calculate metrics
            ground_truth = {
                'calories': dish_data['calories'],
                'fat': dish_data['fat'],
                'carb': dish_data['carb'],
                'protein': dish_data['protein']
            }
            
            metrics = self.reflector.evaluate_prediction(prediction, ground_truth)
            
            # Create trajectory record
            trajectory = TrajectoryRecord(
                dish_id=dish_id,
                image_path=str(image_path),
                prediction=prediction,
                ground_truth=ground_truth,
                metrics=metrics,
                epoch=epoch_num,
                split=split
            )
            
            trajectories.append(trajectory)
            
            # Update bullet usage for training data
            if split == "train":
                success_threshold = float(os.getenv("SUCCESS_THRESHOLD_MAPE", "50.0"))
                prediction_success = metrics.average_mape < success_threshold
                self.generator.update_bullet_usage(
                    self.playbook,
                    prediction,
                    prediction_success,
                    epoch_num
                )
            
            # Batch-based playbook updates for training data
            if split == "train" and len(trajectories) % self.batch_size == 0:
                batch_num = len(trajectories) // self.batch_size
                batch_trajectories = trajectories[-self.batch_size:]
                batch_image_paths = [t.image_path for t in batch_trajectories]
                
                # Set batch number for logging
                self.reflector.current_batch_num = batch_num
                self.curator.current_batch_num = batch_num
                
                try:
                    # Reflector analysis on this batch with retry logic
                    insight = retry_with_backoff(
                        lambda: self.reflector.analyze_trajectories(
                            batch_trajectories, 
                            batch_image_paths,
                            self.playbook
                        )
                    )
                    
                    # Curator update with retry logic
                    self.playbook = retry_with_backoff(
                        lambda: self.curator.update_playbook(
                            self.playbook,
                            insight,
                            epoch_num
                        )
                    )
                    
                    logger.info(
                        "Updated playbook after batch %d: %d total bullets",
                        batch_num,
                        self.playbook.metadata.get('total_bullets', 0)
                    )
                    
                except Exception as e:
                    logger.error("Failed to update playbook after batch %d: %s", 
                               batch_num, e)
                    # Continue training even if playbook update fails
        
        return trajectories
    
    def train(self):
        """Run the complete training loop."""
        logger.info("Starting custom ACE training...")
        
        # Clean up existing training logs for fresh start
        self.cleanup_training_logs()
        
        # Load dataset
        train_pool, test_dataset, excluded_dataset = self.load_dataset()
        
        # Initialize components
        client = genai.Client()
        self.generator = Generator(client)
        self.reflector = Reflector(client)
        self.curator = Curator(client)
        
        # Initialize empty playbook
        self.playbook = ContextPlaybook()
        
        # Training loop
        for epoch_num in range(1, self.num_epochs + 1):
            try:
                # Set up logging for this epoch
                self.setup_epoch_logging(epoch_num)
                
                # Run epoch with retry logic
                train_trajectories, test_trajectories = retry_with_backoff(
                    lambda: self.run_epoch(train_pool, test_dataset, epoch_num)
                )
            except Exception as e:
                logger.error("Failed to complete epoch %d: %s", epoch_num, e)
                # Continue to next epoch even if current epoch fails
                continue
            
            # Calculate epoch metrics (only if we have valid trajectories)
            if train_trajectories and test_trajectories:
                train_avg_mape = (
                    sum(t.metrics.average_mape for t in train_trajectories) 
                    / len(train_trajectories)
                )
                test_avg_mape = (
                    sum(t.metrics.average_mape for t in test_trajectories) 
                    / len(test_trajectories)
                )
            else:
                logger.warning("No valid trajectories for epoch %d, skipping metrics", epoch_num)
                continue
            
            # Save epoch results
            epoch_data = {
                'epoch': epoch_num,
                'train_avg_mape': train_avg_mape,
                'test_avg_mape': test_avg_mape,
                'train_samples': len(train_trajectories),
                'test_samples': len(test_trajectories),
                'playbook_bullets': self.playbook.metadata.get('total_bullets', 0)
            }
            
            self.training_history.append(epoch_data)
            
            # Save playbook to epoch logs
            self.save_playbook_to_epoch_logs(epoch_num)
            
            # Save epoch metrics report
            self.save_epoch_metrics(epoch_num, train_trajectories, test_trajectories)
            
            # Log epoch summary
            logger.info("\n📊 EPOCH %d SUMMARY:", epoch_num)
            logger.info("  Train MAPE: %.1f%%", train_avg_mape)
            logger.info("  Test MAPE: %.1f%%", test_avg_mape)
            logger.info("  Playbook bullets: %d", self.playbook.metadata.get('total_bullets', 0))
        
        # Save final results
        self._save_final_outputs()
        
        logger.info("\n✅ Custom training completed!")
        self._print_final_summary()
    
    def _save_final_outputs(self):
        """Save final training outputs."""
        # Save training history
        history_path = self.output_dir / "custom_training_history.json"
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(self.training_history, f, indent=2, ensure_ascii=False)
        
        # Save final playbook
        playbook_path = self.output_dir / "custom_final_playbook.json"
        with open(playbook_path, 'w', encoding='utf-8') as f:
            json.dump(self.playbook.model_dump(), f, indent=2, ensure_ascii=False)
        
        logger.info("Saved final outputs to %s", self.output_dir)
    
    def _print_final_summary(self):
        """Print final training summary."""
        if not self.training_history:
            return
        
        initial_train = self.training_history[0]['train_avg_mape']
        final_train = self.training_history[-1]['train_avg_mape']
        initial_test = self.training_history[0]['test_avg_mape']
        final_test = self.training_history[-1]['test_avg_mape']
        
        print("\n" + "="*60)
        print("🎯 CUSTOM TRAINING SUMMARY")
        print("="*60)
        print(
            f"Configuration: {self.train_samples_per_epoch} "
            f"train/epoch, {self.test_samples} test, "
            f"{self.num_epochs} epochs"
        )
        print(
            f"Train MAPE: {initial_train:.1f}% → {final_train:.1f}% "
            f"(Δ: {final_train-initial_train:+.1f}%)"
        )
        print(
            f"Test MAPE:  {initial_test:.1f}% → {final_test:.1f}% "
            f"(Δ: {final_test-initial_test:+.1f}%)"
        )
        print(
            f"Final playbook: "
            f"{self.playbook.metadata.get('total_bullets', 0)} bullets"
        )
        print("="*60)


def main():
    """Main entry point for custom training."""
    # Load environment variables
    load_dotenv()
    
    # Check for API key
    if not os.getenv('GEMINI_API_KEY'):
        logger.error("GEMINI_API_KEY environment variable not set!")
        logger.error("Please create a .env file with your API key:")
        logger.error("GEMINI_API_KEY=your_api_key_here")
        sys.exit(1)
    
    # Run custom training
    trainer = CustomACETrainer()
    trainer.train()


if __name__ == "__main__":
    main()
