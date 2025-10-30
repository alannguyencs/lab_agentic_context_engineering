"""
ACE Nutrition Analysis Training Script.

This script implements the Agentic Context Engineering (ACE) training
loop for nutrition analysis. It iteratively improves a context playbook
through Generator → Reflector → Curator cycles over multiple epochs.
"""

import os
import sys
import json
import logging
import random
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime

from dotenv import load_dotenv
from google import genai

# Add algorithms package to path
sys.path.insert(
    0,
    str(Path(__file__).parent)
)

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


class ACETrainer:
    """
    Main trainer for ACE Nutrition Analysis system.
    
    Orchestrates the training loop with Generator, Reflector, and
    Curator components over multiple epochs.
    
    Attributes:
        generator: Generator component for predictions.
        reflector: Reflector component for analysis.
        curator: Curator component for playbook updates.
        playbook: Current context playbook.
        data_dir: Directory containing training data.
        output_dir: Directory for saving outputs.
    """
    
    def __init__(
        self,
        api_key: str,
        data_dir: str,
        output_dir: str,
        model_name: str = "gemini-2.5-pro",
        max_requests_per_minute: int = 8,
        debug_mode: bool = False,
        batch_size: int = 4
    ):
        """
        Initialize the ACE Trainer.
        
        Args:
            api_key: Gemini API key.
            data_dir: Path to data directory with images and metadata.
            output_dir: Path to output directory for results.
            model_name: Gemini model name to use.
            max_requests_per_minute: Maximum API requests per minute.
            debug_mode: If True, limit training samples to 10 for debugging.
            batch_size: Number of training samples to process before playbook update.
        """
        # Initialize Gemini client
        self.client = genai.Client(api_key=api_key)
        
        # Store debug mode and batch size
        self.debug_mode = debug_mode
        self.batch_size = batch_size
        
        # Set up logging directories
        self.log_dir = Path(output_dir) / "training_logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Set up epoch-specific logging
        self.current_epoch_log_dir = None
        
        # Initialize components
        self.generator = Generator(self.client, model_name)
        self.generator.rate_limiter = RateLimiter(
            max_requests=max_requests_per_minute,
            time_window=60
        )
        self.reflector = Reflector(self.client, model_name)
        self.curator = Curator(self.client, model_name)
        
        # Set up component log directories
        self.generator.current_epoch_log_dir = None
        self.reflector.current_epoch_log_dir = None
        self.curator.current_epoch_log_dir = None
        
        # Initialize empty playbook
        self.playbook = ContextPlaybook()
        self.playbook.metadata['created_at'] = datetime.now(
        ).isoformat()
        
        # Set directories
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training history
        self.training_history = []
    
    def load_dataset(self) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """
        Load and split dataset into train/test sets.
        
        Returns:
            Tuple of (train_dataset, test_dataset, excluded_dataset).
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
        
        # Split: 20 test (fixed), remaining for train pool
        test_dataset = valid_dataset[:20]  # Fixed 20 test samples
        train_pool = valid_dataset[20:]  # Remaining samples for training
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
            'samples_per_epoch': 10
        }
        
        split_path = self.output_dir / "train_test_split.json"
        with open(split_path, 'w', encoding='utf-8') as f:
            json.dump(split_info, f, indent=2, ensure_ascii=False)
        
        logger.info("Split information saved to: %s", split_path)
        
        return train_pool, test_dataset, excluded_dataset
    
    def setup_epoch_logging(self, epoch_num: int):
        """
        Set up epoch-specific logging directory and file handlers.
        
        Args:
            epoch_num: Current epoch number.
        """
        # Create epoch-specific log directory
        self.current_epoch_log_dir = self.log_dir / f"epoch_{epoch_num}"
        self.current_epoch_log_dir.mkdir(parents=True, exist_ok=True)
        
        # Set up file handler for this epoch
        epoch_log_file = self.current_epoch_log_dir / "training.log"
        file_handler = logging.FileHandler(epoch_log_file, mode='w', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        
        # Add handler to root logger
        root_logger = logging.getLogger()
        root_logger.addHandler(file_handler)
        
        logger.info("📁 Epoch %d logging setup: %s", epoch_num, self.current_epoch_log_dir)
        
        # Create component-specific subdirectories
        generator_log_dir = self.current_epoch_log_dir / "generator"
        reflector_log_dir = self.current_epoch_log_dir / "reflector"
        curator_log_dir = self.current_epoch_log_dir / "curator"
        
        generator_log_dir.mkdir(parents=True, exist_ok=True)
        reflector_log_dir.mkdir(parents=True, exist_ok=True)
        curator_log_dir.mkdir(parents=True, exist_ok=True)
        
        # Update component log directories
        self.generator.current_epoch_log_dir = generator_log_dir
        self.reflector.current_epoch_log_dir = reflector_log_dir
        self.curator.current_epoch_log_dir = curator_log_dir
    
    def save_playbook_to_epoch_logs(self, epoch_num: int):
        """
        Save playbook snapshot to epoch-specific directory.
        
        Args:
            epoch_num: Current epoch number.
        """
        epoch_log_dir = self.log_dir / f"epoch_{epoch_num}"
        playbook_path = epoch_log_dir / "playbook.json"
        
        with open(playbook_path, 'w', encoding='utf-8') as f:
            json.dump(
                self.playbook.model_dump(),
                f,
                indent=2,
                ensure_ascii=False
            )
        
        logger.info("📚 Playbook saved to epoch logs: %s", playbook_path)
    
    def run_epoch(
        self,
        train_pool: List[Dict],
        test_dataset: List[Dict],
        epoch_num: int
    ) -> Tuple[List[TrajectoryRecord], List[TrajectoryRecord]]:
        """
        Run one training epoch over randomly sampled train and fixed test datasets.
        
        Args:
            train_pool: Pool of training dish metadata to sample from.
            test_dataset: Fixed list of 20 test dish metadata.
            epoch_num: Current epoch number.
            
        Returns:
            Tuple of (train_trajectories, test_trajectories).
        """
        logger.info("\n%s", "="*60)
        logger.info("EPOCH %d", epoch_num)
        logger.info("%s\n", "="*60)
        
        # Randomly sample 10 dishes from training pool each epoch
        random.seed(42 + epoch_num)  # Different seed each epoch
        train_dataset = random.sample(train_pool, 10)
        
        logger.info("Randomly sampled %d dishes from %d training pool", 
                   len(train_dataset), len(train_pool))
        
        # Process training set
        logger.info("Processing TRAIN set (%d dishes)...", len(train_dataset))
        train_trajectories = self._process_dataset(train_dataset, epoch_num, "train")
        
        # Process test set
        logger.info("\nProcessing TEST set (%d dishes)...", len(test_dataset))
        test_trajectories = self._process_dataset(test_dataset, epoch_num, "test")
        
        return train_trajectories, test_trajectories
    
    def _process_dataset(
        self,
        dataset: List[Dict],
        epoch_num: int,
        split: str
    ) -> List[TrajectoryRecord]:
        """
        Process a dataset (train or test) and return trajectories.
        
        Args:
            dataset: List of dish metadata.
            epoch_num: Current epoch number.
            split: Dataset split name ("train" or "test").
            
        Returns:
            List of trajectory records.
        """
        trajectories = []
        
        for idx, dish_data in enumerate(dataset, 1):
            dish_id = dish_data['dish']
            image_path = self.data_dir / dish_data['image']
            
            logger.info(
                "[%d/%d] Processing %s (%s)...",
                idx,
                len(dataset),
                dish_id,
                split.upper()
            )
            
            # Check if image exists
            if not image_path.exists():
                logger.warning("Image not found: %s", image_path)
                continue
            
            # Generator prediction
            prediction = self.generator.predict(
                str(image_path),
                self.playbook
            )
            
            if prediction is None:
                logger.warning(
                    "Failed to generate prediction for %s",
                    dish_id
                )
                continue
            
            # Ground truth
            ground_truth = {
                'calories': dish_data['calories'],
                'fat': dish_data['fat'],
                'carb': dish_data['carb'],
                'protein': dish_data['protein']
            }
            
            # Evaluate prediction
            metrics = self.reflector.evaluate_prediction(
                prediction,
                ground_truth
            )
            
            # Update bullet usage tracking
            success_threshold = float(os.getenv("SUCCESS_THRESHOLD_MAPE", "50.0"))
            prediction_success = metrics.average_mape < success_threshold
            self.generator.update_bullet_usage(
                self.playbook,
                prediction_success,
                epoch_num
            )
            
            # Create trajectory record
            trajectory = TrajectoryRecord(
                dish_id=dish_id,
                prediction=prediction,
                ground_truth=ground_truth,
                metrics=metrics,
                image_path=str(image_path)
            )
            trajectories.append(trajectory)
            
            # Log detailed metrics for each sample
            logger.info(
                "  📊 Results: MAPE=%.1f%% | Cal: %.1f%% | Fat: %.1f%% | "
                "Carb: %.1f%% | Protein: %.1f%%",
                metrics.average_mape,
                metrics.calories_mape,
                metrics.fat_mape,
                metrics.carb_mape,
                metrics.protein_mape
            )
            
            # Show prediction vs actual for key nutrients
            logger.info(
                "  🔍 Prediction vs Actual:"
            )
            logger.info(
                "    Calories: %.1f vs %.1f (diff: %+.1f)",
                prediction.calories, ground_truth['calories'],
                prediction.calories - ground_truth['calories']
            )
            logger.info(
                "    Protein: %.1f vs %.1f (diff: %+.1f)",
                prediction.protein, ground_truth['protein'],
                prediction.protein - ground_truth['protein']
            )
            
            # Batch-based playbook updates for training data
            if split == "train" and len(trajectories) % self.batch_size == 0:
                batch_num = len(trajectories) // self.batch_size
                logger.info(
                    "\n🔄 BATCH %d COMPLETE - Updating playbook...", batch_num
                )
                
                # Get the last batch of trajectories
                batch_trajectories = trajectories[-self.batch_size:]
                
                # Set batch number for logging
                self.reflector.current_batch_num = batch_num
                self.curator.current_batch_num = batch_num
                
                # Extract image paths for this batch
                batch_image_paths = [t.image_path for t in batch_trajectories]
                
                # Reflector analysis on this batch
                insight = self.reflector.analyze_trajectories(batch_trajectories, batch_image_paths)
                logger.info(
                    "  📊 Batch %d: Identified %d error patterns, %d recommendations",
                    batch_num, len(insight.error_patterns), len(insight.recommendations)
                )
                
                # Curator update
                self.playbook = self.curator.update_playbook(
                    self.playbook,
                    insight,
                    epoch_num
                )
                total_bullets = self.playbook.metadata.get('total_bullets', 0)
                logger.info(
                    "  📚 Playbook updated: %d total bullets (targeting: %s)",
                    total_bullets, insight.target_section
                )
            
            # Save partial results every 5 dishes
            if idx % 5 == 0:
                self.save_partial_results(trajectories, epoch_num, split)
        
        return trajectories
    
    def save_partial_results(
        self,
        trajectories: List[TrajectoryRecord],
        epoch_num: int,
        split: str
    ):
        """
        Save partial results for interrupted training.
        
        Args:
            trajectories: List of trajectory records processed so far.
            epoch_num: Current epoch number.
            split: Dataset split name ("train" or "test").
        """
        if not trajectories:
            return
            
        json_path = self.output_dir / f"partial_results_epoch_{epoch_num}_{split}.json"
        
        # Prepare partial results data
        results_data = {
            'epoch': epoch_num,
            'split': split,
            'timestamp': datetime.now().isoformat(),
            'partial': True,
            'results': [],
            'summary': {
                'samples': len(trajectories),
                'avg_mape': 0.0
            }
        }
        
        mape_sum = 0.0
        for traj in trajectories:
            result = {
                'dish_id': traj.dish_id,
                'predicted': {
                    'calories': traj.prediction.calories,
                    'fat': traj.prediction.fat,
                    'carb': traj.prediction.carb,
                    'protein': traj.prediction.protein
                },
                'actual': {
                    'calories': traj.ground_truth['calories'],
                    'fat': traj.ground_truth['fat'],
                    'carb': traj.ground_truth['carb'],
                    'protein': traj.ground_truth['protein']
                },
                'mape': {
                    'calories': traj.metrics.calories_mape,
                    'fat': traj.metrics.fat_mape,
                    'carb': traj.metrics.carb_mape,
                    'protein': traj.metrics.protein_mape,
                    'average': traj.metrics.average_mape
                },
                'dish_components': traj.prediction.dish_components,
                'reasoning': traj.prediction.reasoning
            }
            results_data['results'].append(result)
            mape_sum += traj.metrics.average_mape
        
        # Calculate summary statistics
        if trajectories:
            results_data['summary']['avg_mape'] = mape_sum / len(trajectories)
        
        # Save to JSON file
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, ensure_ascii=False)
        
        # Also save to epoch logs directory
        if self.current_epoch_log_dir:
            epoch_partial_path = self.current_epoch_log_dir / f"partial_results_{split}.json"
            with open(epoch_partial_path, 'w', encoding='utf-8') as f:
                json.dump(results_data, f, indent=2, ensure_ascii=False)
        
        logger.info("Partial results saved to: %s", json_path)
    
    def save_per_image_results(
        self,
        train_trajectories: List[TrajectoryRecord],
        test_trajectories: List[TrajectoryRecord],
        epoch_num: int
    ):
        """
        Save detailed per-image results to JSON.
        
        Args:
            train_trajectories: Training trajectory records.
            test_trajectories: Test trajectory records.
            epoch_num: Current epoch number.
        """
        json_path = self.output_dir / f"results_per_image_epoch_{epoch_num}.json"
        
        # Prepare results data
        results_data = {
            'epoch': epoch_num,
            'timestamp': datetime.now().isoformat(),
            'train_results': [],
            'test_results': [],
            'summary': {
                'train_samples': len(train_trajectories),
                'test_samples': len(test_trajectories),
                'train_avg_mape': 0.0,
                'test_avg_mape': 0.0
            }
        }
        
        # Process training data
        train_mape_sum = 0.0
        for traj in train_trajectories:
            result = {
                'dish_id': traj.dish_id,
                'split': 'train',
                'predicted': {
                    'calories': traj.prediction.calories,
                    'fat': traj.prediction.fat,
                    'carb': traj.prediction.carb,
                    'protein': traj.prediction.protein
                },
                'actual': {
                    'calories': traj.ground_truth['calories'],
                    'fat': traj.ground_truth['fat'],
                    'carb': traj.ground_truth['carb'],
                    'protein': traj.ground_truth['protein']
                },
                'mape': {
                    'calories': traj.metrics.calories_mape,
                    'fat': traj.metrics.fat_mape,
                    'carb': traj.metrics.carb_mape,
                    'protein': traj.metrics.protein_mape,
                    'average': traj.metrics.average_mape
                },
                'dish_components': traj.prediction.dish_components,
                'reasoning': traj.prediction.reasoning
            }
            results_data['train_results'].append(result)
            train_mape_sum += traj.metrics.average_mape
        
        # Process test data
        test_mape_sum = 0.0
        for traj in test_trajectories:
            result = {
                'dish_id': traj.dish_id,
                'split': 'test',
                'predicted': {
                    'calories': traj.prediction.calories,
                    'fat': traj.prediction.fat,
                    'carb': traj.prediction.carb,
                    'protein': traj.prediction.protein
                },
                'actual': {
                    'calories': traj.ground_truth['calories'],
                    'fat': traj.ground_truth['fat'],
                    'carb': traj.ground_truth['carb'],
                    'protein': traj.ground_truth['protein']
                },
                'mape': {
                    'calories': traj.metrics.calories_mape,
                    'fat': traj.metrics.fat_mape,
                    'carb': traj.metrics.carb_mape,
                    'protein': traj.metrics.protein_mape,
                    'average': traj.metrics.average_mape
                },
                'dish_components': traj.prediction.dish_components,
                'reasoning': traj.prediction.reasoning
            }
            results_data['test_results'].append(result)
            test_mape_sum += traj.metrics.average_mape
        
        # Calculate detailed summary statistics
        if train_trajectories:
            results_data['summary']['train_avg_mape'] = train_mape_sum / len(train_trajectories)
            
            # Calculate per-nutrient averages for training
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
            results_data['summary']['test_avg_mape'] = test_mape_sum / len(test_trajectories)
            
            # Calculate per-nutrient averages for testing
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
        
        # Save to JSON file
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, ensure_ascii=False)
        
        # Also save to epoch logs directory
        if self.current_epoch_log_dir:
            epoch_results_path = self.current_epoch_log_dir / "results_per_image.json"
            with open(epoch_results_path, 'w', encoding='utf-8') as f:
                json.dump(results_data, f, indent=2, ensure_ascii=False)
        
        logger.info("Per-image results saved to: %s", json_path)
    
    def save_playbook_snapshot(
        self,
        epoch_num: int,
        avg_mape: float
    ):
        """
        Save current playbook state as a snapshot.
        
        Args:
            epoch_num: Current epoch number.
            avg_mape: Average MAPE for this epoch.
        """
        self.playbook.metadata['epoch'] = epoch_num
        self.playbook.metadata['avg_mape'] = avg_mape
        self.playbook.metadata['saved_at'] = datetime.now().isoformat()
        
        snapshot_path = (
            self.output_dir / f"playbook_epoch_{epoch_num}.json"
        )
        
        with open(snapshot_path, 'w', encoding='utf-8') as f:
            json.dump(
                self.playbook.model_dump(),
                f,
                indent=2,
                ensure_ascii=False
            )
        
        logger.info("Saved playbook snapshot: %s", snapshot_path)
    
    def train(
        self,
        num_epochs: int = 10,
        shuffle: bool = True
    ):
        """
        Run the full ACE training loop.
        
        Args:
            num_epochs: Number of epochs to train.
            shuffle: Whether to shuffle dataset each epoch.
        """
        logger.info("Starting ACE Training")
        logger.info("Output directory: %s", self.output_dir)
        
        # Load and split dataset
        train_pool, test_dataset, excluded_dataset = self.load_dataset()
        logger.info(
            "Training pool: %d dishes, testing: %d dishes (fixed) for %d epochs\n",
            len(train_pool),
            len(test_dataset),
            num_epochs
        )
        logger.info(
            "Each epoch will randomly sample 40 dishes from the %d training pool",
            len(train_pool)
        )
        
        for epoch in range(1, num_epochs + 1):
            # Set up epoch-specific logging
            self.setup_epoch_logging(epoch)
            
            # Run epoch (random sampling happens inside run_epoch)
            train_trajectories, test_trajectories = self.run_epoch(
                train_pool, test_dataset, epoch
            )
            
            if not train_trajectories:
                logger.warning(
                    "No valid training trajectories in epoch %d, skipping",
                    epoch
                )
                continue
            
            # Save per-image results
            self.save_per_image_results(
                train_trajectories, test_trajectories, epoch
            )
            
            # Calculate training metrics
            train_avg_mape = (
                sum(t.metrics.average_mape for t in train_trajectories)
                / len(train_trajectories)
            )
            train_avg_cal_mape = (
                sum(t.metrics.calories_mape for t in train_trajectories)
                / len(train_trajectories)
            )
            train_avg_fat_mape = (
                sum(t.metrics.fat_mape for t in train_trajectories)
                / len(train_trajectories)
            )
            train_avg_carb_mape = (
                sum(t.metrics.carb_mape for t in train_trajectories)
                / len(train_trajectories)
            )
            train_avg_protein_mape = (
                sum(t.metrics.protein_mape for t in train_trajectories)
                / len(train_trajectories)
            )
            
            # Calculate test metrics
            test_avg_mape = (
                sum(t.metrics.average_mape for t in test_trajectories)
                / len(test_trajectories)
            ) if test_trajectories else 0.0
            test_avg_cal_mape = (
                sum(t.metrics.calories_mape for t in test_trajectories)
                / len(test_trajectories)
            ) if test_trajectories else 0.0
            test_avg_fat_mape = (
                sum(t.metrics.fat_mape for t in test_trajectories)
                / len(test_trajectories)
            ) if test_trajectories else 0.0
            test_avg_carb_mape = (
                sum(t.metrics.carb_mape for t in test_trajectories)
                / len(test_trajectories)
            ) if test_trajectories else 0.0
            test_avg_protein_mape = (
                sum(t.metrics.protein_mape for t in test_trajectories)
                / len(test_trajectories)
            ) if test_trajectories else 0.0
            
            # Log detailed epoch summary
            logger.info("\n%s", "="*80)
            logger.info("EPOCH %d DETAILED RESULTS", epoch)
            logger.info("%s", "="*80)
            
            # Training set results
            logger.info("\n📊 TRAINING SET RESULTS (%d samples):", len(train_trajectories))
            logger.info("  Overall Performance:")
            logger.info("    Average MAPE: %.2f%%", train_avg_mape)
            logger.info("    Calories MAPE: %.2f%%", train_avg_cal_mape)
            logger.info("    Fat MAPE: %.2f%%", train_avg_fat_mape)
            logger.info("    Carb MAPE: %.2f%%", train_avg_carb_mape)
            logger.info("    Protein MAPE: %.2f%%", train_avg_protein_mape)
            
            # Show individual training results
            if train_trajectories:
                logger.info("\n  Individual Training Results:")
                for i, traj in enumerate(train_trajectories[:5], 1):  # Show first 5
                    logger.info("    [%d] %s: MAPE=%.1f%% | Cal=%.1f%% | Fat=%.1f%% | Carb=%.1f%% | Protein=%.1f%%",
                        i, traj.dish_id, traj.metrics.average_mape,
                        traj.metrics.calories_mape, traj.metrics.fat_mape,
                        traj.metrics.carb_mape, traj.metrics.protein_mape)
                if len(train_trajectories) > 5:
                    logger.info("    ... and %d more training samples", len(train_trajectories) - 5)
            
            # Test set results
            logger.info("\n🧪 TEST SET RESULTS (%d samples):", len(test_trajectories))
            logger.info("  Overall Performance:")
            logger.info("    Average MAPE: %.2f%%", test_avg_mape)
            logger.info("    Calories MAPE: %.2f%%", test_avg_cal_mape)
            logger.info("    Fat MAPE: %.2f%%", test_avg_fat_mape)
            logger.info("    Carb MAPE: %.2f%%", test_avg_carb_mape)
            logger.info("    Protein MAPE: %.2f%%", test_avg_protein_mape)
            
            # Show individual test results
            if test_trajectories:
                logger.info("\n  Individual Test Results:")
                for i, traj in enumerate(test_trajectories[:5], 1):  # Show first 5
                    logger.info("    [%d] %s: MAPE=%.1f%% | Cal=%.1f%% | Fat=%.1f%% | Carb=%.1f%% | Protein=%.1f%%",
                        i, traj.dish_id, traj.metrics.average_mape,
                        traj.metrics.calories_mape, traj.metrics.fat_mape,
                        traj.metrics.carb_mape, traj.metrics.protein_mape)
                if len(test_trajectories) > 5:
                    logger.info("    ... and %d more test samples", len(test_trajectories) - 5)
            
            # Performance comparison
            logger.info("\n📈 PERFORMANCE COMPARISON:")
            if train_trajectories and test_trajectories:
                mape_diff = test_avg_mape - train_avg_mape
                if mape_diff > 0:
                    logger.info("  Test set is %.2f%% worse than training (overfitting risk)", mape_diff)
                else:
                    logger.info("  Test set is %.2f%% better than training (good generalization)", abs(mape_diff))
            
            # Best and worst performers
            if train_trajectories:
                best_train = min(train_trajectories, key=lambda t: t.metrics.average_mape)
                worst_train = max(train_trajectories, key=lambda t: t.metrics.average_mape)
                logger.info("\n🏆 TRAINING SET EXTREMES:")
                logger.info("  Best: %s (MAPE=%.1f%%)", best_train.dish_id, best_train.metrics.average_mape)
                logger.info("  Worst: %s (MAPE=%.1f%%)", worst_train.dish_id, worst_train.metrics.average_mape)
            
            if test_trajectories:
                best_test = min(test_trajectories, key=lambda t: t.metrics.average_mape)
                worst_test = max(test_trajectories, key=lambda t: t.metrics.average_mape)
                logger.info("\n🏆 TEST SET EXTREMES:")
                logger.info("  Best: %s (MAPE=%.1f%%)", best_test.dish_id, best_test.metrics.average_mape)
                logger.info("  Worst: %s (MAPE=%.1f%%)", worst_test.dish_id, worst_test.metrics.average_mape)
            
            # Save epoch history
            epoch_history = {
                'epoch': epoch,
                'train_samples': len(train_trajectories),
                'test_samples': len(test_trajectories),
                'train_avg_mape': train_avg_mape,
                'train_calories_mape': train_avg_cal_mape,
                'train_fat_mape': train_avg_fat_mape,
                'train_carb_mape': train_avg_carb_mape,
                'train_protein_mape': train_avg_protein_mape,
                'test_avg_mape': test_avg_mape,
                'test_calories_mape': test_avg_cal_mape,
                'test_fat_mape': test_avg_fat_mape,
                'test_carb_mape': test_avg_carb_mape,
                'test_protein_mape': test_avg_protein_mape,
                'playbook_bullets': (
                    self.playbook.metadata.get('total_bullets', 0)
                )
            }
            self.training_history.append(epoch_history)
            
            # Note: Playbook updates now happen at batch level during training
            # No epoch-level playbook updates needed
            
            # Save playbook snapshot
            self.save_playbook_snapshot(epoch, train_avg_mape)
            
            # Save playbook to epoch logs directory
            self.save_playbook_to_epoch_logs(epoch)
            
            # Final epoch summary table
            logger.info("\n%s", "="*80)
            logger.info("📋 EPOCH %d SUMMARY TABLE", epoch)
            logger.info("%s", "="*80)
            logger.info("| Metric           | Training | Testing | Difference |")
            logger.info("|------------------|----------|---------|------------|")
            logger.info("| Average MAPE     | %7.2f%% | %6.2f%% | %+9.2f%% |", 
                       train_avg_mape, test_avg_mape, test_avg_mape - train_avg_mape)
            logger.info("| Calories MAPE    | %7.2f%% | %6.2f%% | %+9.2f%% |", 
                       train_avg_cal_mape, test_avg_cal_mape, test_avg_cal_mape - train_avg_cal_mape)
            logger.info("| Fat MAPE         | %7.2f%% | %6.2f%% | %+9.2f%% |", 
                       train_avg_fat_mape, test_avg_fat_mape, test_avg_fat_mape - train_avg_fat_mape)
            logger.info("| Carb MAPE        | %7.2f%% | %6.2f%% | %+9.2f%% |", 
                       train_avg_carb_mape, test_avg_carb_mape, test_avg_carb_mape - train_avg_carb_mape)
            logger.info("| Protein MAPE     | %7.2f%% | %6.2f%% | %+9.2f%% |", 
                       train_avg_protein_mape, test_avg_protein_mape, test_avg_protein_mape - train_avg_protein_mape)
            logger.info("| Samples          | %7d | %6d | %+9d |", 
                       len(train_trajectories), len(test_trajectories), len(test_trajectories) - len(train_trajectories))
            logger.info("%s", "="*80)
            
            logger.info("\n%s\n", "="*80)
        
        # Save final outputs
        self._save_final_outputs()
    
    def _save_final_outputs(self):
        """Save final playbook and training history."""
        # Save final playbook
        final_playbook_path = self.output_dir / "final_playbook.json"
        with open(final_playbook_path, 'w', encoding='utf-8') as f:
            json.dump(
                self.playbook.model_dump(),
                f,
                indent=2,
                ensure_ascii=False
            )
        logger.info("Saved final playbook: %s", final_playbook_path)
        
        # Save training history
        history_path = self.output_dir / "training_history.json"
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(
                self.training_history,
                f,
                indent=2,
                ensure_ascii=False
            )
        logger.info("Saved training history: %s", history_path)
        
        # Print final summary
        logger.info("\n%s", "="*60)
        logger.info("TRAINING COMPLETE")
        logger.info("%s", "="*60)
        logger.info("Total epochs: %d", len(self.training_history))
        if self.training_history:
            initial_mape = self.training_history[0]['train_avg_mape']
            final_mape = self.training_history[-1]['train_avg_mape']
            improvement = initial_mape - final_mape
            logger.info("Initial MAPE: %.2f%%", initial_mape)
            logger.info("Final MAPE: %.2f%%", final_mape)
            logger.info("Improvement: %.2f%%", improvement)
        logger.info(
            "Final playbook bullets: %d",
            self.playbook.metadata.get('total_bullets', 0)
        )
        logger.info("%s", "="*60)


def main():
    """Main entry point for training script."""
    # Load environment variables from .env file
    load_dotenv()
    
    # Get API key from environment
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        logger.error("GEMINI_API_KEY not found in environment variables")
        logger.error("Please set GEMINI_API_KEY in your .env file or environment")
        logger.error("Example .env file:")
        logger.error("GEMINI_API_KEY=your-gemini-api-key-here")
        sys.exit(1)
    
    # Set paths
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data" / "nutrition5k_samples"
    output_dir = data_dir  # Save outputs with the data
    
    # Configuration from environment or defaults
    NUM_EPOCHS = int(os.getenv('NUM_EPOCHS', '10'))
    MAX_REQUESTS = int(os.getenv('MAX_REQUESTS_PER_MINUTE', '8'))
    DEBUG_MODE = os.getenv('DEBUG_MODE', 'false').lower() == 'true'
    BATCH_SIZE = int(os.getenv('BATCH_SIZE', '1'))
    
    logger.info("Configuration:")
    logger.info("  Epochs: %d", NUM_EPOCHS)
    logger.info("  Max requests/minute: %d", MAX_REQUESTS)
    logger.info("  Debug mode: %s", DEBUG_MODE)
    logger.info("  Batch size: %d", BATCH_SIZE)
    
    # Initialize trainer
    trainer = ACETrainer(
        api_key=api_key,
        data_dir=str(data_dir),
        output_dir=str(output_dir),
        max_requests_per_minute=MAX_REQUESTS,
        debug_mode=DEBUG_MODE,
        batch_size=BATCH_SIZE
    )
    
    # Run training
    trainer.train(num_epochs=NUM_EPOCHS, shuffle=True)


if __name__ == "__main__":
    main()
