"""
AutoML Vision Trainer for Embryo Images

Trains AutoML Vision model on embryo images for feature extraction.
"""

from google.cloud import aiplatform
from typing import Optional
import logging
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VisionTrainer:
    """Train AutoML Vision model for embryo classification."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.project_id = self.config['gcp']['project_id']
        self.region = self.config['gcp']['region']
        self.vision_config = self.config['vertex_ai']['vision']
        
        aiplatform.init(project=self.project_id, location=self.region)
        logger.info(f"VisionTrainer initialized for project: {self.project_id}")
        
    def train(
        self,
        dataset_csv_uri: str,
        model_display_name: str,
        budget_hours: Optional[int] = None
    ) -> aiplatform.Model:
        """
        Train AutoML Vision model.
        
        Args:
            dataset_csv_uri: GCS URI to training CSV
            model_display_name: Display name for model
            budget_hours: Training budget in hours
            
        Returns:
            Trained AutoML model
        """
        budget = budget_hours or self.vision_config['budget_hours']
        
        logger.info(f"Creating AutoML Vision dataset from {dataset_csv_uri}")
        
        dataset = aiplatform.ImageDataset.create(
            display_name=f"{model_display_name}_dataset",
            gcs_source=dataset_csv_uri,
            import_schema_uri=aiplatform.schema.dataset.ioformat.image.single_label_classification
        )
        
        logger.info(f"Starting AutoML Vision training (budget: {budget} hours)")
        
        job = aiplatform.AutoMLImageTrainingJob(
            display_name=f"{model_display_name}_training_job",
            prediction_type="classification",
            multi_label=False,
            model_type="CLOUD",
            base_model=None
        )
        
        model = job.run(
            dataset=dataset,
            model_display_name=model_display_name,
            training_fraction_split=0.8,
            validation_fraction_split=0.1,
            test_fraction_split=0.1,
            budget_milli_node_hours=budget * 1000,
            disable_early_stopping=False
        )
        
        logger.info(f"Training complete. Model ID: {model.resource_name}")
        return model


def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-uri", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--budget-hours", type=int, default=10)
    
    args = parser.parse_args()
    
    trainer = VisionTrainer()
    model = trainer.train(
        dataset_csv_uri=args.csv_uri,
        model_display_name=args.model_name,
        budget_hours=args.budget_hours
    )
    
    print(f"Model trained: {model.resource_name}")


if __name__ == "__main__":
    main()
