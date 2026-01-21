"""
Feature Extractor for Embryo Analysis

Extracts morphological and temporal features from embryo images:
- Morphological measurements (size, shape, texture)
- Cell counting and tracking
- Developmental timing calculations
- Quality scores (fragmentation, symmetry, granularity)
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from scipy import ndimage
from skimage import measure, morphology, feature
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Extract quantitative features from embryo images.
    
    Features include:
    - Morphometric: size, shape, area, perimeter
    - Texture: entropy, homogeneity, contrast
    - Developmental: cell count, symmetry, fragmentation
    - Temporal: division timings, growth rate
    """
    
    def __init__(self):
        """Initialize feature extractor."""
        logger.info("FeatureExtractor initialized")
        
    def extract_all_features(
        self,
        image: np.ndarray,
        metadata: Optional[Dict] = None
    ) -> Dict[str, float]:
        """
        Extract comprehensive feature set from embryo image.
        
        Args:
            image: Preprocessed embryo image (H, W, C) or (H, W)
            metadata: Optional metadata (timepoint, stage, etc.)
            
        Returns:
            Dictionary of features
        """
        features = {}
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
            
        # 1. Morphometric features
        morphometric = self.extract_morphometric_features(gray)
        features.update(morphometric)
        
        # 2. Texture features
        texture = self.extract_texture_features(gray)
        features.update(texture)
        
        # 3. Cell-specific features
        cell_features = self.extract_cell_features(gray)
        features.update(cell_features)
        
        # 4. Quality scores
        quality = self.compute_quality_scores(gray)
        features.update(quality)
        
        # 5. Zona pellucida features
        zona_features = self.extract_zona_features(gray)
        features.update(zona_features)
        
        return features
        
    def extract_morphometric_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        Extract basic morphometric measurements.
        
        Args:
            image: Grayscale image
            
        Returns:
            Dictionary of morphometric features
        """
        features = {}
        
        # Threshold image to segment embryo
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find largest connected component (embryo)
        labeled = measure.label(binary)
        regions = measure.regionprops(labeled)
        
        if not regions:
            logger.warning("No regions detected in image")
            return self._get_default_morphometric_features()
            
        # Get largest region (embryo)
        embryo_region = max(regions, key=lambda r: r.area)
        
        # Basic measurements
        features['area'] = float(embryo_region.area)
        features['perimeter'] = float(embryo_region.perimeter)
        features['circularity'] = 4 * np.pi * embryo_region.area / (embryo_region.perimeter ** 2 + 1e-7)
        
        # Bounding box
        minr, minc, maxr, maxc = embryo_region.bbox
        features['bbox_width'] = float(maxc - minc)
        features['bbox_height'] = float(maxr - minr)
        features['aspect_ratio'] = features['bbox_width'] / (features['bbox_height'] + 1e-7)
        
        # Equivalent diameter
        features['equivalent_diameter'] = float(embryo_region.equivalent_diameter)
        
        # Eccentricity (0 = circle, 1 = line)
        features['eccentricity'] = float(embryo_region.eccentricity)
        
        # Solidity (convexity measure)
        features['solidity'] = float(embryo_region.solidity)
        
        # Extent (ratio of region area to bounding box area)
        features['extent'] = float(embryo_region.extent)
        
        # Major and minor axis lengths
        features['major_axis_length'] = float(embryo_region.major_axis_length)
        features['minor_axis_length'] = float(embryo_region.minor_axis_length)
        
        return features
        
    def extract_texture_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        Extract texture-based features using GLCM and other methods.
        
        Args:
            image: Grayscale image
            
        Returns:
            Dictionary of texture features
        """
        features = {}
        
        # Normalize to uint8
        if image.dtype != np.uint8:
            image_uint8 = ((image - image.min()) / (image.max() - image.min() + 1e-7) * 255).astype(np.uint8)
        else:
            image_uint8 = image
            
        # 1. Entropy (randomness measure)
        features['entropy'] = float(feature.shannon_entropy(image_uint8))
        
        # 2. Standard deviation (texture roughness)
        features['texture_std'] = float(np.std(image_uint8))
        
        # 3. Local Binary Pattern (texture pattern)
        lbp = self._compute_lbp(image_uint8)
        features['lbp_mean'] = float(np.mean(lbp))
        features['lbp_std'] = float(np.std(lbp))
        
        # 4. Edge density (using Canny edge detection)
        edges = cv2.Canny(image_uint8, 50, 150)
        features['edge_density'] = float(np.sum(edges > 0) / edges.size)
        
        # 5. Gradient magnitude
        grad_x = cv2.Sobel(image_uint8, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(image_uint8, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        features['gradient_mean'] = float(np.mean(gradient_magnitude))
        features['gradient_std'] = float(np.std(gradient_magnitude))
        
        return features
        
    def extract_cell_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        Extract cell-specific features (cell count, distribution).
        
        Args:
            image: Grayscale image
            
        Returns:
            Dictionary of cell features
        """
        features = {}
        
        # Apply adaptive thresholding for cell detection
        adaptive_thresh = cv2.adaptiveThreshold(
            image if image.dtype == np.uint8 else ((image - image.min()) / (image.max() - image.min() + 1e-7) * 255).astype(np.uint8),
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11,
            2
        )
        
        # Morphological operations to separate cells
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Watershed segmentation for cell separation
        # Distance transform
        dist_transform = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
        
        # Find local maxima (cell centers)
        _, sure_fg = cv2.threshold(dist_transform, 0.3 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        
        # Label connected components
        n_cells, labels = cv2.connectedComponents(sure_fg)
        
        features['cell_count'] = float(n_cells - 1)  # Subtract background
        
        # Cell size distribution
        if n_cells > 1:
            cell_sizes = []
            for i in range(1, n_cells):
                cell_mask = (labels == i)
                cell_sizes.append(np.sum(cell_mask))
                
            if cell_sizes:
                features['cell_size_mean'] = float(np.mean(cell_sizes))
                features['cell_size_std'] = float(np.std(cell_sizes))
                features['cell_size_cv'] = features['cell_size_std'] / (features['cell_size_mean'] + 1e-7)
            else:
                features['cell_size_mean'] = 0.0
                features['cell_size_std'] = 0.0
                features['cell_size_cv'] = 0.0
        else:
            features['cell_size_mean'] = 0.0
            features['cell_size_std'] = 0.0
            features['cell_size_cv'] = 0.0
            
        return features
        
    def compute_quality_scores(self, image: np.ndarray) -> Dict[str, float]:
        """
        Compute embryo quality scores.
        
        Scores include:
        - Fragmentation: 0-4 (0=none, 4=severe)
        - Symmetry: 0-4 (4=perfect symmetry)
        - Granularity: 0-4 (0=smooth, 4=very granular)
        
        Args:
            image: Grayscale image
            
        Returns:
            Dictionary of quality scores
        """
        features = {}
        
        # 1. Fragmentation score (based on small disconnected regions)
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Invert to detect dark fragments
        binary_inv = cv2.bitwise_not(binary)
        
        # Find connected components
        n_components, labels, stats, _ = cv2.connectedComponentsWithStats(binary_inv, connectivity=8)
        
        # Count small fragments (excluding background and main embryo)
        fragment_count = 0
        total_area = image.shape[0] * image.shape[1]
        
        for i in range(1, n_components):
            area = stats[i, cv2.CC_STAT_AREA]
            # Fragments are typically 1-5% of total area
            if 0.01 * total_area < area < 0.05 * total_area:
                fragment_count += 1
                
        # Map fragment count to 0-4 scale
        fragmentation_score = min(4.0, fragment_count / 3.0)
        features['fragmentation_score'] = float(fragmentation_score)
        
        # 2. Symmetry score (based on radial symmetry)
        center_y, center_x = np.array(image.shape) // 2
        
        # Compare opposite quadrants
        top_left = image[:center_y, :center_x]
        top_right = np.fliplr(image[:center_y, center_x:])
        bottom_left = np.flipud(image[center_y:, :center_x])
        bottom_right = np.fliplr(np.flipud(image[center_y:, center_x:]))
        
        # Compute correlation between opposite quadrants
        min_shape = (min(top_left.shape[0], top_right.shape[0]), 
                    min(top_left.shape[1], bottom_left.shape[1]))
        
        top_left = top_left[:min_shape[0], :min_shape[1]]
        top_right = top_right[:min_shape[0], :min_shape[1]]
        bottom_left = bottom_left[:min_shape[0], :min_shape[1]]
        bottom_right = bottom_right[:min_shape[0], :min_shape[1]]
        
        # Calculate correlations
        corr_horizontal = np.corrcoef(top_left.flatten(), top_right.flatten())[0, 1]
        corr_vertical = np.corrcoef(top_left.flatten(), bottom_left.flatten())[0, 1]
        corr_diagonal = np.corrcoef(top_left.flatten(), bottom_right.flatten())[0, 1]
        
        # Average correlation as symmetry measure
        avg_symmetry = np.mean([corr_horizontal, corr_vertical, corr_diagonal])
        symmetry_score = max(0.0, min(4.0, avg_symmetry * 4.0))
        features['symmetry_score'] = float(symmetry_score)
        
        # 3. Granularity score (based on high-frequency texture)
        # Apply high-pass filter
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        high_freq = cv2.absdiff(image, blurred)
        
        # Normalize granularity to 0-4 scale
        granularity = np.mean(high_freq) / 64.0 * 4.0  # Assuming max is around 64
        features['granularity_score'] = float(min(4.0, granularity))
        
        return features
        
    def extract_zona_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        Extract zona pellucida (outer membrane) features.
        
        Args:
            image: Grayscale image
            
        Returns:
            Dictionary of zona features
        """
        features = {}
        
        # Edge detection to find boundaries
        edges = cv2.Canny(image, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get largest contour (outer boundary - zona pellucida)
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Fit ellipse to zona
            if len(largest_contour) >= 5:
                ellipse = cv2.fitEllipse(largest_contour)
                (center_x, center_y), (major_axis, minor_axis), angle = ellipse
                
                features['zona_major_axis'] = float(major_axis)
                features['zona_minor_axis'] = float(minor_axis)
                features['zona_eccentricity'] = float(np.sqrt(1 - (minor_axis / (major_axis + 1e-7)) ** 2))
                
                # Estimate zona thickness (simplified)
                # This would require more sophisticated segmentation in practice
                contour_area = cv2.contourArea(largest_contour)
                ellipse_area = np.pi * major_axis * minor_axis / 4
                
                # Rough estimate: assume inner circle is 80% of outer
                estimated_thickness = (major_axis - major_axis * 0.8) / 2
                features['zona_thickness'] = float(estimated_thickness)
            else:
                features['zona_major_axis'] = 0.0
                features['zona_minor_axis'] = 0.0
                features['zona_eccentricity'] = 0.0
                features['zona_thickness'] = 0.0
        else:
            features['zona_major_axis'] = 0.0
            features['zona_minor_axis'] = 0.0
            features['zona_eccentricity'] = 0.0
            features['zona_thickness'] = 0.0
            
        return features
        
    def compute_temporal_features(
        self,
        frame_features: List[Dict[str, float]],
        time_intervals: List[float]
    ) -> Dict[str, float]:
        """
        Compute temporal features from time-lapse sequence.
        
        Args:
            frame_features: List of feature dictionaries for each frame
            time_intervals: Time in hours for each frame
            
        Returns:
            Dictionary of temporal features
        """
        temporal_features = {}
        
        if not frame_features:
            return temporal_features
            
        # Convert to DataFrame for easier manipulation
        df = pd.DataFrame(frame_features)
        
        # 1. Growth rate (change in area over time)
        if 'area' in df.columns and len(df) > 1:
            area_values = df['area'].values
            time_diffs = np.diff(time_intervals)
            area_diffs = np.diff(area_values)
            
            if len(time_diffs) > 0:
                growth_rates = area_diffs / (time_diffs + 1e-7)
                temporal_features['mean_growth_rate'] = float(np.mean(growth_rates))
                temporal_features['std_growth_rate'] = float(np.std(growth_rates))
                temporal_features['max_growth_rate'] = float(np.max(growth_rates))
                
        # 2. Division regularity (coefficient of variation in cell doubling times)
        if 'cell_count' in df.columns:
            cell_counts = df['cell_count'].values
            
            # Find division events (when cell count increases)
            division_indices = np.where(np.diff(cell_counts) > 0)[0]
            
            if len(division_indices) > 1:
                division_times = [time_intervals[i] for i in division_indices]
                division_intervals = np.diff(division_times)
                
                temporal_features['division_regularity'] = float(
                    np.std(division_intervals) / (np.mean(division_intervals) + 1e-7)
                )
                temporal_features['mean_division_interval'] = float(np.mean(division_intervals))
            else:
                temporal_features['division_regularity'] = 0.0
                temporal_features['mean_division_interval'] = 0.0
                
        # 3. Fragmentation dynamics
        if 'fragmentation_score' in df.columns:
            frag_scores = df['fragmentation_score'].values
            temporal_features['mean_fragmentation'] = float(np.mean(frag_scores))
            temporal_features['max_fragmentation'] = float(np.max(frag_scores))
            temporal_features['fragmentation_trend'] = float(np.polyfit(range(len(frag_scores)), frag_scores, 1)[0])
            
        # 4. Symmetry dynamics
        if 'symmetry_score' in df.columns:
            symm_scores = df['symmetry_score'].values
            temporal_features['mean_symmetry'] = float(np.mean(symm_scores))
            temporal_features['min_symmetry'] = float(np.min(symm_scores))
            
        return temporal_features
        
    def _compute_lbp(self, image: np.ndarray, radius: int = 1, n_points: int = 8) -> np.ndarray:
        """
        Compute Local Binary Pattern.
        
        Args:
            image: Grayscale image
            radius: Radius of circular neighborhood
            n_points: Number of circularly symmetric neighbor points
            
        Returns:
            LBP pattern image
        """
        # Simplified LBP implementation
        height, width = image.shape
        lbp = np.zeros_like(image, dtype=np.float32)
        
        for i in range(radius, height - radius):
            for j in range(radius, width - radius):
                center = image[i, j]
                pattern = 0
                
                for k in range(n_points):
                    angle = 2 * np.pi * k / n_points
                    x = int(i + radius * np.cos(angle))
                    y = int(j + radius * np.sin(angle))
                    
                    if image[x, y] >= center:
                        pattern |= (1 << k)
                        
                lbp[i, j] = pattern
                
        return lbp
        
    def _get_default_morphometric_features(self) -> Dict[str, float]:
        """Return default morphometric features when segmentation fails."""
        return {
            'area': 0.0,
            'perimeter': 0.0,
            'circularity': 0.0,
            'bbox_width': 0.0,
            'bbox_height': 0.0,
            'aspect_ratio': 0.0,
            'equivalent_diameter': 0.0,
            'eccentricity': 0.0,
            'solidity': 0.0,
            'extent': 0.0,
            'major_axis_length': 0.0,
            'minor_axis_length': 0.0
        }


def main():
    """Example usage of FeatureExtractor."""
    import argparse
    from image_processor import ImageProcessor
    
    parser = argparse.ArgumentParser(description="Extract features from embryo images")
    parser.add_argument("--input", required=True, help="Input image path")
    parser.add_argument("--output", help="Output CSV path for features")
    
    args = parser.parse_args()
    
    # Load and preprocess image
    processor = ImageProcessor()
    image = processor.load_image(args.input)
    
    if image is None:
        logger.error(f"Failed to load image: {args.input}")
        return
        
    # Extract features
    extractor = FeatureExtractor()
    features = extractor.extract_all_features(image)
    
    # Print features
    print("\nExtracted Features:")
    print("=" * 50)
    for feature_name, feature_value in features.items():
        print(f"{feature_name:30s}: {feature_value:10.4f}")
        
    # Save to CSV if output path provided
    if args.output:
        df = pd.DataFrame([features])
        df.to_csv(args.output, index=False)
        logger.info(f"Features saved to {args.output}")


if __name__ == "__main__":
    main()
