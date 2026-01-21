"""
AutoML Tabular Trainer for Embryo Viability Prediction
"""

from google.cloud import aiplatform
from typing import Optional
import logging
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TabularTrainer:
    """Train AutoML Tabular model for viability prediction."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.project_id = self.config['gcp']['project_id']
        self.region = self.config['gcp']['region']
        self.tabular_config = self.config['vertex_ai']['tabular']
        
        aiplatform.init(project=self.project_id, location=self.region)
        
    def train(
        self,
        dataset_csv_uri: str,
        target_column: str,
        model_display_name: str,
        budget_hours: Optional[int] = None
    ) -> aiplatform.Model:
        """Train AutoML Tabular model."""
        
        budget = budget_hours or self.tabular_config['budget_hours']
        
        logger.info(f"Creating tabular dataset from {dataset_csv_uri}")
        
        dataset = aiplatform.TabularDataset.create(
            display_name=f"{model_display_name}_dataset",
            gcs_source=dataset_csv_uri
        )
        
        logger.info(f"Starting AutoML Tabular training (budget: {budget} hours)")
        
        job = aiplatform.AutoMLTabularTrainingJob(
            display_name=f"{model_display_name}_training_job",
            optimization_prediction_type="classification",
            optimization_objective="maximize-au-roc"
        )
        
        model = job.run(
            dataset=dataset,
            target_column=target_column,
            model_display_name=model_display_name,
            training_fraction_split=0.8,
            validation_fraction_split=0.1,
            test_fraction_split=0.1,
            budget_milli_node_hours=budget * 1000,
            disable_early_stopping=False
        )
        
        logger.info(f"Training complete. Model: {model.resource_name}")
        return model


def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-uri", required=True)
    parser.add_argument("--target", default="viability_label")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--budget-hours", type=int, default=8)
    
    args = parser.parse_args()
    
    trainer = TabularTrainer()
    model = trainer.train(
        dataset_csv_uri=args.csv_uri,
        target_column=args.target,
        model_display_name=args.model_name,
        budget_hours=args.budget_hours
    )
    
    print(f"Model trained: {model.resource_name}")


if __name__ == "__main__":
    main()
