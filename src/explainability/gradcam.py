"""
Grad-CAM Explainability for Embryo Viability Predictions

Implements Gradient-weighted Class Activation Mapping (Grad-CAM) to visualize
which regions of embryo images most influence the model's predictions.

Medical AI Best Practices:
- Provide visual explanations for clinical trust
- Highlight morphological features used in prediction
- Enable clinicians to validate model reasoning
"""

import numpy as np
import cv2
import tensorflow as tf
from typing import Tuple, Optional
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GradCAM:
    """
    Grad-CAM implementation for embryo image explanation.
    
    Reference: Selvaraju et al. (2017) - Grad-CAM: Visual Explanations from
    Deep Networks via Gradient-based Localization
    """
    
    def __init__(
        self,
        model: tf.keras.Model,
        layer_name: Optional[str] = None
    ):
        """
        Initialize Grad-CAM.
        
        Args:
            model: Trained Keras model
            layer_name: Name of target convolutional layer (default: last conv layer)
        """
        self.model = model
        
        # Find last convolutional layer if not specified
        if layer_name is None:
            for layer in reversed(self.model.layers):
                if len(layer.output_shape) == 4:  # Conv layer has 4D output
                    layer_name = layer.name
                    break
                    
        if layer_name is None:
            raise ValueError("Could not find convolutional layer in model")
            
        self.layer_name = layer_name
        logger.info(f"Grad-CAM initialized with layer: {layer_name}")
        
        # Create grad model
        self.grad_model = tf.keras.models.Model(
            inputs=[self.model.inputs],
            outputs=[
                self.model.get_layer(layer_name).output,
                self.model.output
            ]
        )
        
    def generate_heatmap(
        self,
        image: np.ndarray,
        class_idx: Optional[int] = None
    ) -> Tuple[np.ndarray, float]:
        """
        Generate Grad-CAM heatmap for an image.
        
        Args:
            image: Input image (preprocessed, shape: [1, H, W, 3])
            class_idx: Target class index (if None, uses predicted class)
            
        Returns:
            Tuple of (heatmap, prediction_score)
        """
        # Ensure batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
            
        # Forward pass with gradient tape
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(image)
            
            # Get class index if not provided
            if class_idx is None:
                class_idx = tf.argmax(predictions[0])
                
            # Get prediction score for target class
            class_channel = predictions[:, class_idx]
            
        # Compute gradients of class score w.r.t. feature map
        grads = tape.gradient(class_channel, conv_outputs)
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Multiply feature map by gradient importance
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # ReLU to keep only positive influences
        heatmap = tf.maximum(heatmap, 0)
        
        # Normalize heatmap
        heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-10)
        
        return heatmap.numpy(), float(predictions[0, class_idx])
        
    def overlay_heatmap(
        self,
        heatmap: np.ndarray,
        original_image: np.ndarray,
        alpha: float = 0.4,
        colormap: int = cv2.COLORMAP_JET
    ) -> np.ndarray:
        """
        Overlay heatmap on original image.
        
        Args:
            heatmap: Grad-CAM heatmap (H, W)
            original_image: Original image (H, W, 3), uint8
            alpha: Transparency factor for heatmap
            colormap: OpenCV colormap
            
        Returns:
            Overlaid image
        """
        # Resize heatmap to match image size
        heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
        
        # Convert heatmap to uint8
        heatmap = np.uint8(255 * heatmap)
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap, colormap)
        
        # Ensure original image is uint8
        if original_image.dtype != np.uint8:
            original_image = np.uint8(255 * original_image)
            
        # Overlay heatmap on image
        overlaid = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)
        
        return overlaid
        
    def generate_guided_gradcam(
        self,
        image: np.ndarray,
        class_idx: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate Guided Grad-CAM (more fine-grained).
        
        Args:
            image: Input image
            class_idx: Target class index
            
        Returns:
            Guided Grad-CAM visualization
        """
        # Generate regular Grad-CAM
        heatmap, _ = self.generate_heatmap(image, class_idx)
        
        # Generate guided backpropagation
        with tf.GradientTape() as tape:
            tape.watch(image)
            _, predictions = self.grad_model(image)
            
            if class_idx is None:
                class_idx = tf.argmax(predictions[0])
                
            class_channel = predictions[:, class_idx]
            
        # Compute gradients
        grads = tape.gradient(class_channel, image)
        
        # Apply ReLU to gradients (guided backprop)
        grads = tf.maximum(grads, 0)
        
        # Normalize
        grads = grads / (tf.reduce_max(grads) + 1e-10)
        
        # Resize heatmap to image size
        heatmap_resized = cv2.resize(
            heatmap,
            (image.shape[2], image.shape[1])
        )
        
        # Element-wise multiplication
        guided_gradcam = grads[0].numpy() * heatmap_resized[..., np.newaxis]
        
        return guided_gradcam
        
    def explain_prediction(
        self,
        image: np.ndarray,
        original_image: np.ndarray,
        output_path: Optional[str] = None,
        show_scores: bool = True
    ) -> dict:
        """
        Generate comprehensive explanation for a prediction.
        
        Args:
            image: Preprocessed image for model
            original_image: Original image for visualization
            output_path: Path to save visualization
            show_scores: Whether to include scores in output
            
        Returns:
            Dictionary with explanation results
        """
        # Generate heatmap
        heatmap, prediction_score = self.generate_heatmap(image)
        
        # Get predicted class
        predictions = self.model.predict(image, verbose=0)
        predicted_class = np.argmax(predictions[0])
        
        # Create overlay
        overlaid = self.overlay_heatmap(heatmap, original_image)
        
        # Generate guided Grad-CAM (optional, more computational)
        # guided = self.generate_guided_gradcam(image)
        
        results = {
            'predicted_class': int(predicted_class),
            'confidence': float(prediction_score),
            'all_predictions': predictions[0].tolist(),
            'heatmap': heatmap,
            'visualization': overlaid
        }
        
        # Save visualization if path provided
        if output_path:
            self._save_explanation(
                overlaid,
                heatmap,
                prediction_score,
                predicted_class,
                output_path
            )
            
        return results
        
    def _save_explanation(
        self,
        overlaid: np.ndarray,
        heatmap: np.ndarray,
        score: float,
        class_idx: int,
        output_path: str
    ):
        """Save Grad-CAM explanation to file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create side-by-side visualization
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap),
            cv2.COLORMAP_JET
        )
        
        # Resize for consistency
        h, w = overlaid.shape[:2]
        heatmap_colored = cv2.resize(heatmap_colored, (w, h))
        
        # Combine images
        combined = np.hstack([overlaid, heatmap_colored])
        
        # Add text annotations
        label_text = f"Class: {class_idx} | Confidence: {score:.3f}"
        cv2.putText(
            combined,
            label_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )
        
        # Save
        cv2.imwrite(str(output_path), combined)
        logger.info(f"Explanation saved to {output_path}")


def batch_explain(
    model: tf.keras.Model,
    images_dir: str,
    output_dir: str,
    layer_name: Optional[str] = None
):
    """
    Generate Grad-CAM explanations for batch of images.
    
    Args:
        model: Trained model
        images_dir: Directory with images to explain
        output_dir: Output directory for explanations
        layer_name: Target layer name
    """
    from image_processor import ImageProcessor
    
    gradcam = GradCAM(model, layer_name)
    processor = ImageProcessor()
    
    images_path = Path(images_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    image_files = list(images_path.glob("*.png")) + list(images_path.glob("*.jpg"))
    
    logger.info(f"Generating explanations for {len(image_files)} images...")
    
    for img_file in image_files:
        # Load and preprocess
        original = processor.load_image(str(img_file))
        if original is None:
            continue
            
        processed = processor.preprocess(original, resize=True, normalize=True)
        processed = np.expand_dims(processed, axis=0)
        
        # Generate explanation
        output_file = output_path / f"gradcam_{img_file.name}"
        
        gradcam.explain_prediction(
            image=processed,
            original_image=original,
            output_path=str(output_file)
        )
        
    logger.info(f"Explanations saved to {output_dir}")


def main():
    """Example usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate Grad-CAM explanations")
    parser.add_argument("--model-path", required=True, help="Path to saved model")
    parser.add_argument("--image", help="Single image to explain")
    parser.add_argument("--images-dir", help="Directory of images to explain")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--layer", help="Target layer name")
    
    args = parser.parse_args()
    
    # Load model
    logger.info(f"Loading model from {args.model_path}")
    model = tf.keras.models.load_model(args.model_path)
    
    if args.image:
        # Single image
        from image_processor import ImageProcessor
        processor = ImageProcessor()
        
        original = processor.load_image(args.image)
        processed = processor.preprocess(original)
        processed = np.expand_dims(processed, axis=0)
        
        gradcam = GradCAM(model, args.layer)
        output_file = Path(args.output_dir) / "gradcam_explanation.png"
        
        gradcam.explain_prediction(
            image=processed,
            original_image=original,
            output_path=str(output_file)
        )
        
    elif args.images_dir:
        # Batch processing
        batch_explain(
            model=model,
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            layer_name=args.layer
        )
    else:
        parser.error("Provide either --image or --images-dir")


if __name__ == "__main__":
    main()
