"""
Image Processor for Embryo Viability Analysis

Handles preprocessing of time-lapse and static embryo images:
- Quality control and validation
- Normalization and standardization
- Augmentation for training data
- Frame extraction from time-lapse sequences
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List, Dict
import logging
from PIL import Image, ImageEnhance
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImageProcessor:
    """
    Process embryo images with quality control and standardization.
    
    Medical AI Best Practices:
    - Preserve image quality for diagnostic purposes
    - Document all transformations for regulatory compliance
    - Apply consistent preprocessing across train/val/test
    - Implement quality control checks
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize processor with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.image_config = self.config['data']['image']
        self.qc_config = self.config['data']['quality_control']
        self.preproc_config = self.config['preprocessing']['image_processing']
        
        self.target_size = tuple(self.image_config['target_size'])
        self.normalization_mean = np.array(self.preproc_config['normalization']['mean'])
        self.normalization_std = np.array(self.preproc_config['normalization']['std'])
        
        logger.info(f"ImageProcessor initialized with target size: {self.target_size}")
        
    def load_image(self, image_path: str) -> Optional[np.ndarray]:
        """
        Load image from path.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Image as numpy array (H, W, C) or None if failed
        """
        try:
            # Support multiple formats
            path = Path(image_path)
            
            if path.suffix.lower() in ['.dcm', '.dicom']:
                # Handle DICOM medical images
                import pydicom
                ds = pydicom.dcmread(image_path)
                image = ds.pixel_array
                
                # Convert to RGB if grayscale
                if len(image.shape) == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                # Standard image formats (PNG, JPG, TIFF)
                image = cv2.imread(str(image_path))
                if image is None:
                    logger.warning(f"Failed to load image: {image_path}")
                    return None
                    
                # Convert BGR to RGB
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
            return image
            
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            return None
            
    def quality_control(self, image: np.ndarray) -> Tuple[bool, Dict[str, float]]:
        """
        Perform quality control checks on embryo image.
        
        Args:
            image: Input image (H, W, C)
            
        Returns:
            Tuple of (passed, metrics_dict)
        """
        metrics = {}
        passed = True
        
        # Convert to grayscale for quality metrics
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # 1. Brightness check
        mean_brightness = np.mean(gray)
        metrics['brightness'] = float(mean_brightness)
        
        if mean_brightness < self.qc_config['min_brightness']:
            logger.warning(f"Image too dark: {mean_brightness:.2f}")
            passed = False
        elif mean_brightness > self.qc_config['max_brightness']:
            logger.warning(f"Image too bright: {mean_brightness:.2f}")
            passed = False
            
        # 2. Contrast check
        contrast = np.std(gray) / (np.mean(gray) + 1e-7)
        metrics['contrast'] = float(contrast)
        
        if contrast < self.qc_config['min_contrast']:
            logger.warning(f"Low contrast: {contrast:.3f}")
            passed = False
            
        # 3. Blur detection (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        metrics['sharpness'] = float(laplacian_var)
        
        if laplacian_var < self.qc_config['blur_threshold']:
            logger.warning(f"Image too blurry: {laplacian_var:.2f}")
            passed = False
            
        # 4. Check for artifacts (very high frequency noise)
        # High values might indicate compression artifacts
        high_freq = np.mean(np.abs(gray[1:] - gray[:-1]))
        metrics['noise_level'] = float(high_freq)
        
        return passed, metrics
        
    def preprocess(
        self,
        image: np.ndarray,
        resize: bool = True,
        normalize: bool = True,
        augment: bool = False
    ) -> np.ndarray:
        """
        Preprocess embryo image for model input.
        
        Args:
            image: Input image (H, W, C)
            resize: Whether to resize to target size
            normalize: Whether to normalize pixel values
            augment: Whether to apply data augmentation (training only)
            
        Returns:
            Preprocessed image
        """
        processed = image.copy()
        
        # 1. Resize if needed
        if resize:
            processed = self._resize_image(processed)
            
        # 2. Apply augmentation (training only)
        if augment:
            processed = self._augment_image(processed)
            
        # 3. Normalize pixel values
        if normalize:
            processed = self._normalize_image(processed)
            
        return processed
        
    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        """Resize image to target size."""
        method = self.preproc_config['resize_method']
        
        # Map resize method to cv2 interpolation
        interpolation_map = {
            'bilinear': cv2.INTER_LINEAR,
            'bicubic': cv2.INTER_CUBIC,
            'lanczos': cv2.INTER_LANCZOS4,
            'nearest': cv2.INTER_NEAREST
        }
        
        interpolation = interpolation_map.get(method, cv2.INTER_LINEAR)
        
        # Apply cropping if specified
        crop_method = self.preproc_config['crop_method']
        if crop_method == 'center':
            image = self._center_crop(image)
        elif crop_method == 'random':
            image = self._random_crop(image)
            
        # Resize to target size
        resized = cv2.resize(image, self.target_size, interpolation=interpolation)
        
        return resized
        
    def _center_crop(self, image: np.ndarray) -> np.ndarray:
        """Apply center crop to image."""
        h, w = image.shape[:2]
        target_h, target_w = self.target_size
        
        # Calculate crop dimensions to maintain aspect ratio
        aspect_ratio = target_w / target_h
        current_ratio = w / h
        
        if current_ratio > aspect_ratio:
            # Wider than target - crop width
            new_w = int(h * aspect_ratio)
            start_x = (w - new_w) // 2
            cropped = image[:, start_x:start_x + new_w]
        else:
            # Taller than target - crop height
            new_h = int(w / aspect_ratio)
            start_y = (h - new_h) // 2
            cropped = image[start_y:start_y + new_h, :]
            
        return cropped
        
    def _random_crop(self, image: np.ndarray) -> np.ndarray:
        """Apply random crop to image (for augmentation)."""
        h, w = image.shape[:2]
        target_h, target_w = self.target_size
        
        # Calculate crop dimensions
        aspect_ratio = target_w / target_h
        
        if w / h > aspect_ratio:
            new_w = int(h * aspect_ratio)
            start_x = np.random.randint(0, w - new_w + 1)
            cropped = image[:, start_x:start_x + new_w]
        else:
            new_h = int(w / aspect_ratio)
            start_y = np.random.randint(0, h - new_h + 1)
            cropped = image[start_y:start_y + new_h, :]
            
        return cropped
        
    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image using ImageNet statistics.
        
        Args:
            image: Image with pixel values in [0, 255]
            
        Returns:
            Normalized image
        """
        # Convert to float and scale to [0, 1]
        normalized = image.astype(np.float32) / 255.0
        
        # Apply mean and std normalization
        normalized = (normalized - self.normalization_mean) / self.normalization_std
        
        return normalized
        
    def _augment_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply data augmentation to image.
        
        Medical AI considerations:
        - Avoid augmentations that could alter diagnostic features
        - No vertical flips (embryo orientation matters)
        - Limited rotations (preserve morphology)
        - Subtle brightness/contrast changes
        """
        aug_config = self.config['preprocessing']['augmentation']
        
        if not aug_config['enabled']:
            return image
            
        # Convert to PIL Image for augmentation
        pil_image = Image.fromarray(image)
        
        # 1. Horizontal flip (50% probability)
        if np.random.random() < aug_config['horizontal_flip']:
            pil_image = pil_image.transpose(Image.FLIP_LEFT_RIGHT)
            
        # 2. Rotation (limited to preserve morphology)
        max_rotation = aug_config['rotation_degrees']
        if max_rotation > 0:
            angle = np.random.uniform(-max_rotation, max_rotation)
            pil_image = pil_image.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
            
        # 3. Brightness adjustment
        brightness_range = aug_config['brightness_range']
        brightness_factor = np.random.uniform(*brightness_range)
        enhancer = ImageEnhance.Brightness(pil_image)
        pil_image = enhancer.enhance(brightness_factor)
        
        # 4. Contrast adjustment
        contrast_range = aug_config['contrast_range']
        contrast_factor = np.random.uniform(*contrast_range)
        enhancer = ImageEnhance.Contrast(pil_image)
        pil_image = enhancer.enhance(contrast_factor)
        
        # 5. Zoom (subtle)
        zoom_range = aug_config['zoom_range']
        zoom_factor = np.random.uniform(*zoom_range)
        
        if zoom_factor != 1.0:
            w, h = pil_image.size
            new_w, new_h = int(w * zoom_factor), int(h * zoom_factor)
            pil_image = pil_image.resize((new_w, new_h), Image.BILINEAR)
            
            # Crop to original size
            left = (new_w - w) // 2
            top = (new_h - h) // 2
            pil_image = pil_image.crop((left, top, left + w, top + h))
            
        # Convert back to numpy array
        augmented = np.array(pil_image)
        
        return augmented
        
    def process_timelapse_sequence(
        self,
        sequence_dir: str,
        frame_pattern: str = "*.png"
    ) -> List[np.ndarray]:
        """
        Process time-lapse image sequence for a single embryo.
        
        Args:
            sequence_dir: Directory containing time-lapse frames
            frame_pattern: Glob pattern to match frame files
            
        Returns:
            List of processed frames
        """
        sequence_path = Path(sequence_dir)
        frame_files = sorted(sequence_path.glob(frame_pattern))
        
        if not frame_files:
            logger.warning(f"No frames found in {sequence_dir} with pattern {frame_pattern}")
            return []
            
        logger.info(f"Processing {len(frame_files)} frames from {sequence_dir}")
        
        processed_frames = []
        quality_metrics = []
        
        for frame_file in frame_files:
            # Load image
            image = self.load_image(str(frame_file))
            if image is None:
                continue
                
            # Quality control
            passed, metrics = self.quality_control(image)
            quality_metrics.append(metrics)
            
            if not passed:
                logger.warning(f"Frame {frame_file.name} failed quality control")
                # You may choose to skip or still include with warning
                
            # Preprocess
            processed = self.preprocess(image, resize=True, normalize=True, augment=False)
            processed_frames.append(processed)
            
        # Log quality metrics summary
        if quality_metrics:
            avg_brightness = np.mean([m['brightness'] for m in quality_metrics])
            avg_sharpness = np.mean([m['sharpness'] for m in quality_metrics])
            logger.info(f"Average brightness: {avg_brightness:.2f}, sharpness: {avg_sharpness:.2f}")
            
        return processed_frames
        
    def extract_key_frames(
        self,
        frames: List[np.ndarray],
        key_timepoints: List[int]
    ) -> Dict[str, np.ndarray]:
        """
        Extract key developmental stage frames from time-lapse sequence.
        
        Args:
            frames: List of all frames
            key_timepoints: Indices of key developmental stages
                           (e.g., [2-cell, 4-cell, 8-cell, morula, blastocyst])
            
        Returns:
            Dictionary mapping stage name to frame
        """
        stage_names = [
            "2-cell", "3-cell", "4-cell", "5-cell", "8-cell",
            "morula", "early_blastocyst", "expanded_blastocyst"
        ]
        
        key_frames = {}
        
        for idx, timepoint in enumerate(key_timepoints):
            if timepoint < len(frames):
                stage_name = stage_names[idx] if idx < len(stage_names) else f"stage_{idx}"
                key_frames[stage_name] = frames[timepoint]
            else:
                logger.warning(f"Timepoint {timepoint} exceeds sequence length {len(frames)}")
                
        return key_frames
        
    def save_processed_image(
        self,
        image: np.ndarray,
        output_path: str,
        denormalize: bool = True
    ):
        """
        Save processed image to file.
        
        Args:
            image: Processed image
            output_path: Path to save image
            denormalize: Whether to denormalize before saving
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Denormalize if needed
        if denormalize:
            image = self._denormalize_image(image)
            
        # Convert float to uint8
        if image.dtype == np.float32 or image.dtype == np.float64:
            image = np.clip(image * 255, 0, 255).astype(np.uint8)
            
        # Convert RGB to BGR for OpenCV
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Save image
        cv2.imwrite(str(output_path), image_bgr)
        logger.debug(f"Saved processed image to {output_path}")
        
    def _denormalize_image(self, image: np.ndarray) -> np.ndarray:
        """Reverse normalization transformation."""
        denormalized = image * self.normalization_std + self.normalization_mean
        return denormalized


def main():
    """Example usage of ImageProcessor."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Process embryo images")
    parser.add_argument("--input", required=True, help="Input image or directory")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--augment", action="store_true", help="Apply augmentation")
    parser.add_argument("--timelapse", action="store_true", help="Process as time-lapse sequence")
    
    args = parser.parse_args()
    
    processor = ImageProcessor()
    
    if args.timelapse:
        # Process time-lapse sequence
        frames = processor.process_timelapse_sequence(args.input)
        
        # Save processed frames
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for i, frame in enumerate(frames):
            output_path = output_dir / f"frame_{i:04d}.png"
            processor.save_processed_image(frame, str(output_path))
            
        logger.info(f"Processed {len(frames)} frames to {args.output}")
        
    else:
        # Process single image
        image = processor.load_image(args.input)
        if image is None:
            logger.error(f"Failed to load image: {args.input}")
            return
            
        # Quality control
        passed, metrics = processor.quality_control(image)
        logger.info(f"Quality control: {'PASSED' if passed else 'FAILED'}")
        logger.info(f"Metrics: {metrics}")
        
        # Preprocess
        processed = processor.preprocess(image, augment=args.augment)
        
        # Save
        output_path = Path(args.output) / Path(args.input).name
        processor.save_processed_image(processed, str(output_path))
        
        logger.info(f"Processed image saved to {output_path}")


if __name__ == "__main__":
    main()
