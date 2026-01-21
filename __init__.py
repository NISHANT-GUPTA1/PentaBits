"""Embryo Viability Analysis System"""

__version__ = "1.0.0"
__author__ = "Embryo Analysis Team"
__description__ = "AI-powered embryo viability analysis using Google Cloud Vertex AI"

# Package metadata
__all__ = [
    # Preprocessing
    "ImageProcessor",
    "FeatureExtractor",
    "TemporalAggregator",
    
    # GCS utilities
    "GCSUploader",
    "DatasetCreator",
    
    # Training
    "VisionTrainer",
    "TabularTrainer",
    
    # Inference
    "EmbryoPredictor",
    "EmbryoRanker",
    
    # Evaluation
    "ClinicalMetrics",
    
    # Explainability
    "GradCAM"
]

# Import main classes for easier access
try:
    from src.preprocessing.image_processor import ImageProcessor
    from src.preprocessing.feature_extractor import FeatureExtractor
    from src.preprocessing.temporal_aggregator import TemporalAggregator
    
    from src.gcs.uploader import GCSUploader
    from src.gcs.dataset_creator import DatasetCreator
    
    from src.training.vision_trainer import VisionTrainer
    from src.training.tabular_trainer import TabularTrainer
    
    from src.inference.predictor import EmbryoPredictor, EmbryoRanker
    
    from src.evaluation.metrics import ClinicalMetrics
    
    from src.explainability.gradcam import GradCAM
    
except ImportError as e:
    # Allow package to be imported even if dependencies aren't installed
    import warnings
    warnings.warn(f"Some modules could not be imported: {e}")
