"""Main preprocessing script - orchestrates the entire preprocessing pipeline."""

import argparse
import logging
from pathlib import Path
import yaml
import pandas as pd

from src.preprocessing.image_processor import ImageProcessor
from src.preprocessing.feature_extractor import FeatureExtractor
from src.preprocessing.temporal_aggregator import TemporalAggregator
from src.gcs.dataset_creator import DatasetCreator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Preprocess embryo data for training")
    parser.add_argument("--timelapse-dir", help="Time-lapse sequences directory")
    parser.add_argument("--static-dir", help="Static images directory")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--config", default="config/config.yaml", help="Config file")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("Starting embryo data preprocessing...")
    
    # Initialize processors
    image_processor = ImageProcessor(args.config)
    feature_extractor = FeatureExtractor()
    
    # Process static images
    if args.static_dir:
        logger.info("Processing static images...")
        static_dir = Path(args.static_dir)
        static_output = output_dir / "static"
        static_output.mkdir(exist_ok=True)
        
        image_count = 0
        for img_path in static_dir.glob("*.png"):
            logger.info(f"Processing {img_path.name}")
            
            # Load image
            image = image_processor.load_image(str(img_path))
            if image is None:
                continue
                
            # Quality control
            passed, metrics = image_processor.quality_control(image)
            if not passed:
                logger.warning(f"Image {img_path.name} failed quality control")
                
            # Preprocess
            processed = image_processor.preprocess(image, resize=True, normalize=True)
            
            # Save
            output_path = static_output / img_path.name
            image_processor.save_processed_image(processed, str(output_path))
            image_count += 1
            
        logger.info(f"Processed {image_count} static images")
        
    # Process time-lapse sequences
    if args.timelapse_dir:
        logger.info("Processing time-lapse sequences...")
        timelapse_dir = Path(args.timelapse_dir)
        
        # Use TemporalAggregator for batch processing
        aggregator = TemporalAggregator(args.config)
        
        # Aggregate all sequences
        output_csv = output_dir / "timelapse_features.csv"
        aggregator.batch_aggregate(
            sequences_dir=timelapse_dir,
            output_csv=str(output_csv)
        )
        
        logger.info(f"Time-lapse features saved to {output_csv}")
        
    logger.info("Preprocessing complete!")
    logger.info(f"Output saved to: {output_dir}")


if __name__ == "__main__":
    main()
