"""
Embryo Viability Predictor

Combines Vision and Tabular models for comprehensive embryo viability prediction.
"""

from google.cloud import aiplatform
import numpy as np
from typing import Dict, List, Optional, Union
import logging
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbryoPredictor:
    """
    End-to-end predictor for embryo viability.
    
    Pipeline:
    1. Extract visual features using Vision model
    2. Combine with temporal/clinical features
    3. Predict viability using Tabular model
    4. Rank embryos by predicted viability
    """
    
    def __init__(
        self,
        vision_endpoint: str,
        tabular_endpoint: str,
        config_path: str = "config/config.yaml"
    ):
        """
        Initialize predictor with deployed endpoints.
        
        Args:
            vision_endpoint: Vision model endpoint ID
            tabular_endpoint: Tabular model endpoint ID
            config_path: Configuration file path
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.project_id = self.config['gcp']['project_id']
        self.region = self.config['gcp']['region']
        
        # Initialize Vertex AI
        aiplatform.init(project=self.project_id, location=self.region)
        
        # Load endpoints
        self.vision_endpoint = aiplatform.Endpoint(vision_endpoint)
        self.tabular_endpoint = aiplatform.Endpoint(tabular_endpoint)
        
        logger.info("EmbryoPredictor initialized")
        
    def predict_single(
        self,
        image_path: str,
        clinical_features: Dict[str, float]
    ) -> Dict:
        """
        Predict viability for single embryo.
        
        Args:
            image_path: Path to embryo image
            clinical_features: Dictionary of clinical features
            
        Returns:
            Prediction results with viability score
        """
        # Extract visual features
        visual_features = self._extract_visual_features(image_path)
        
        # Combine features
        combined_features = {**visual_features, **clinical_features}
        
        # Predict viability
        prediction = self._predict_viability(combined_features)
        
        return {
            'viability_score': prediction['score'],
            'viability_label': prediction['label'],
            'confidence': prediction['confidence'],
            'visual_features': visual_features,
            'clinical_features': clinical_features
        }
        
    def predict_batch(
        self,
        embryo_data: List[Dict]
    ) -> List[Dict]:
        """
        Predict viability for multiple embryos.
        
        Args:
            embryo_data: List of dicts with 'image_path' and 'clinical_features'
            
        Returns:
            List of predictions
        """
        predictions = []
        
        for embryo in embryo_data:
            try:
                prediction = self.predict_single(
                    image_path=embryo['image_path'],
                    clinical_features=embryo['clinical_features']
                )
                prediction['embryo_id'] = embryo.get('embryo_id', 'unknown')
                predictions.append(prediction)
                
            except Exception as e:
                logger.error(f"Error predicting {embryo.get('embryo_id')}: {e}")
                
        return predictions
        
    def rank_embryos(
        self,
        predictions: List[Dict],
        top_k: Optional[int] = None
    ) -> List[Dict]:
        """
        Rank embryos by predicted viability.
        
        Args:
            predictions: List of prediction results
            top_k: Return top K embryos (None for all)
            
        Returns:
            Ranked list of predictions
        """
        # Sort by viability score (descending)
        ranked = sorted(
            predictions,
            key=lambda x: x['viability_score'],
            reverse=True
        )
        
        # Add rank
        for i, pred in enumerate(ranked, 1):
            pred['rank'] = i
            
        if top_k:
            ranked = ranked[:top_k]
            
        return ranked
        
    def _extract_visual_features(self, image_path: str) -> Dict[str, float]:
        """Extract features using Vision model."""
        # Load and preprocess image
        from image_processor import ImageProcessor
        processor = ImageProcessor()
        
        image = processor.load_image(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
            
        processed = processor.preprocess(image)
        
        # Get prediction from Vision model
        instances = [{"content": processed.tolist()}]
        response = self.vision_endpoint.predict(instances=instances)
        
        # Extract embeddings and confidence
        predictions = response.predictions[0]
        
        return {
            'vision_confidence': float(predictions.get('confidence', 0.0)),
            'vision_class': predictions.get('displayName', 'unknown')
        }
        
    def _predict_viability(self, features: Dict) -> Dict:
        """Predict viability using Tabular model."""
        # Format features for Tabular model
        instances = [features]
        
        # Get prediction
        response = self.tabular_endpoint.predict(instances=instances)
        prediction = response.predictions[0]
        
        # Extract viability score
        if isinstance(prediction, dict):
            score = prediction.get('score', prediction.get('value', 0.5))
            label = prediction.get('classes', ['viable'])[0]
        else:
            score = float(prediction)
            label = 'viable' if score > 0.5 else 'non_viable'
            
        return {
            'score': float(score),
            'label': label,
            'confidence': abs(score - 0.5) * 2  # Convert to 0-1 confidence
        }


class EmbryoRanker:
    """Rank and recommend embryos for transfer."""
    
    def __init__(self, threshold: float = 0.5):
        """
        Initialize ranker.
        
        Args:
            threshold: Minimum viability score for recommendation
        """
        self.threshold = threshold
        
    def recommend_for_transfer(
        self,
        predictions: List[Dict],
        n_embryos: int = 1,
        consider_age: bool = True
    ) -> List[Dict]:
        """
        Recommend embryos for transfer.
        
        Args:
            predictions: Embryo predictions
            n_embryos: Number of embryos to transfer
            consider_age: Whether to consider patient age in decision
            
        Returns:
            Recommended embryos with reasoning
        """
        # Filter by threshold
        viable = [
            p for p in predictions
            if p['viability_score'] >= self.threshold
        ]
        
        if not viable:
            logger.warning("No embryos meet viability threshold")
            return []
            
        # Sort by score
        viable = sorted(viable, key=lambda x: x['viability_score'], reverse=True)
        
        # Adjust for patient age if needed
        if consider_age:
            viable = self._adjust_for_age(viable)
            
        # Select top N
        recommended = viable[:n_embryos]
        
        # Add recommendation reasoning
        for i, embryo in enumerate(recommended, 1):
            embryo['recommendation'] = {
                'priority': i,
                'reason': self._generate_reason(embryo),
                'alternative_count': len(viable) - i
            }
            
        return recommended
        
    def _adjust_for_age(self, predictions: List[Dict]) -> List[Dict]:
        """Adjust rankings based on patient age."""
        # Simplified: In practice, would use age-specific models
        for pred in predictions:
            age = pred.get('clinical_features', {}).get('patient_age', 35)
            
            # Adjust score based on age
            if age > 40:
                pred['age_adjusted_score'] = pred['viability_score'] * 0.9
            elif age < 30:
                pred['age_adjusted_score'] = pred['viability_score'] * 1.05
            else:
                pred['age_adjusted_score'] = pred['viability_score']
                
        # Re-sort by adjusted score
        return sorted(predictions, key=lambda x: x['age_adjusted_score'], reverse=True)
        
    def _generate_reason(self, embryo: Dict) -> str:
        """Generate human-readable recommendation reason."""
        score = embryo['viability_score']
        confidence = embryo['confidence']
        
        if score > 0.8 and confidence > 0.7:
            return "High viability with strong confidence"
        elif score > 0.7:
            return "Good viability score"
        elif score > 0.6:
            return "Moderate viability, consider patient factors"
        else:
            return "Meets minimum threshold"


def main():
    """Example usage."""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--vision-endpoint", required=True)
    parser.add_argument("--tabular-endpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--patient-age", type=int, required=True)
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = EmbryoPredictor(
        vision_endpoint=args.vision_endpoint,
        tabular_endpoint=args.tabular_endpoint
    )
    
    # Clinical features
    clinical_features = {
        'patient_age': args.patient_age,
        'bmi': 24.5,
        'amh_level': 3.2
    }
    
    # Predict
    result = predictor.predict_single(
        image_path=args.image,
        clinical_features=clinical_features
    )
    
    print("\nPrediction Results:")
    print(f"Viability Score: {result['viability_score']:.3f}")
    print(f"Label: {result['viability_label']}")
    print(f"Confidence: {result['confidence']:.3f}")


if __name__ == "__main__":
    main()
