"""Main training script - orchestrates model training pipeline."""

import argparse
import logging
from pathlib import Path
import yaml
import time

from src.training.vision_trainer import VisionTrainer
from src.training.tabular_trainer import TabularTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train embryo viability models")
    parser.add_argument("--stage", choices=['vision', 'tabular', 'both'], default='both')
    parser.add_argument("--vision-csv-uri", help="GCS URI to vision training CSV")
    parser.add_argument("--tabular-csv-uri", help="GCS URI to tabular training CSV")
    parser.add_argument("--vision-budget", type=int, default=10, help="Vision training hours")
    parser.add_argument("--tabular-budget", type=int, default=8, help="Tabular training hours")
    parser.add_argument("--config", default="config/config.yaml")
    
    args = parser.parse_args()
    
    logger.info("="*60)
    logger.info("EMBRYO VIABILITY MODEL TRAINING")
    logger.info("="*60)
    
    # Track training results
    results = {}
    
    # Stage 1: Train Vision Model
    if args.stage in ['vision', 'both']:
        logger.info("\n[STAGE 1] Training AutoML Vision Model")
        logger.info("-"*60)
        
        if not args.vision_csv_uri:
            raise ValueError("--vision-csv-uri required for vision training")
            
        vision_trainer = VisionTrainer(args.config)
        
        start_time = time.time()
        vision_model = vision_trainer.train(
            dataset_csv_uri=args.vision_csv_uri,
            model_display_name="embryo_vision_v1",
            budget_hours=args.vision_budget
        )
        
        training_time = (time.time() - start_time) / 3600  # hours
        
        results['vision'] = {
            'model_resource_name': vision_model.resource_name,
            'model_display_name': vision_model.display_name,
            'training_time_hours': f"{training_time:.2f}",
            'budget_hours': args.vision_budget
        }
        
        logger.info(f"\n[SUCCESS] Vision model trained")
        logger.info(f"Model ID: {vision_model.resource_name}")
        logger.info(f"Training time: {training_time:.2f} hours")
        
    # Stage 2: Train Tabular Model
    if args.stage in ['tabular', 'both']:
        logger.info("\n[STAGE 2] Training AutoML Tabular Model")
        logger.info("-"*60)
        
        if not args.tabular_csv_uri:
            raise ValueError("--tabular-csv-uri required for tabular training")
            
        tabular_trainer = TabularTrainer(args.config)
        
        start_time = time.time()
        tabular_model = tabular_trainer.train(
            dataset_csv_uri=args.tabular_csv_uri,
            target_column="viability_label",
            model_display_name="embryo_tabular_v1",
            budget_hours=args.tabular_budget
        )
        
        training_time = (time.time() - start_time) / 3600
        
        results['tabular'] = {
            'model_resource_name': tabular_model.resource_name,
            'model_display_name': tabular_model.display_name,
            'training_time_hours': f"{training_time:.2f}",
            'budget_hours': args.tabular_budget
        }
        
        logger.info(f"\n[SUCCESS] Tabular model trained")
        logger.info(f"Model ID: {tabular_model.resource_name}")
        logger.info(f"Training time: {training_time:.2f} hours")
        
    # Save training results
    import json
    results_file = Path("training_results.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
        
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE")
    logger.info("="*60)
    logger.info(f"Results saved to: {results_file}")
    logger.info("\nNext steps:")
    logger.info("1. Deploy models to endpoints")
    logger.info("2. Run evaluation on test set")
    logger.info("3. Generate Grad-CAM explanations")


if __name__ == "__main__":
    main()
