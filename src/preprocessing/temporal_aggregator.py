"""
Temporal Aggregator for Time-lapse Embryo Analysis

Aggregates temporal features from time-lapse sequences to embryo-level features:
- Morphokinetic timing calculation
- Developmental milestone detection
- Temporal statistics aggregation
- Sequence quality assessment
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import logging
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TemporalAggregator:
    """
    Aggregate time-lapse sequence features to embryo-level summary.
    
    Medical context:
    - Morphokinetic parameters are key predictors of viability
    - Timing of cleavage events correlates with developmental competence
    - Irregular division patterns indicate chromosomal abnormalities
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize aggregator with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.frame_interval = self.config['data']['timelapse']['frame_interval_minutes']
        self.expected_frames = self.config['data']['timelapse']['frames_per_embryo']
        
        # Morphokinetic timing parameters (hours from fertilization)
        self.timing_features = self.config['preprocessing']['temporal_features']['timings']
        
        logger.info(f"TemporalAggregator initialized (frame interval: {self.frame_interval} min)")
        
    def aggregate_sequence(
        self,
        frame_features: List[Dict[str, float]],
        embryo_id: str,
        metadata: Optional[Dict] = None
    ) -> Dict[str, float]:
        """
        Aggregate frame-level features to embryo-level features.
        
        Args:
            frame_features: List of feature dictionaries for each frame
            embryo_id: Unique embryo identifier
            metadata: Optional metadata (patient info, cycle info)
            
        Returns:
            Dictionary of aggregated embryo-level features
        """
        aggregated = {'embryo_id': embryo_id}
        
        if not frame_features:
            logger.warning(f"No frame features provided for embryo {embryo_id}")
            return aggregated
            
        # Convert to DataFrame for easier manipulation
        df = pd.DataFrame(frame_features)
        
        # Add time column (hours from fertilization)
        df['time_hours'] = np.arange(len(df)) * (self.frame_interval / 60.0)
        
        # 1. Compute morphokinetic timings
        timing_features = self.compute_morphokinetic_timings(df)
        aggregated.update(timing_features)
        
        # 2. Aggregate morphological features (mean, std, min, max)
        morphological = self.aggregate_morphological_features(df)
        aggregated.update(morphological)
        
        # 3. Compute quality score trajectories
        quality_trajectories = self.aggregate_quality_scores(df)
        aggregated.update(quality_trajectories)
        
        # 4. Compute dynamic features (growth rates, regularity)
        dynamic_features = self.compute_dynamic_features(df)
        aggregated.update(dynamic_features)
        
        # 5. Sequence quality metrics
        sequence_quality = self.assess_sequence_quality(df)
        aggregated.update(sequence_quality)
        
        # 6. Add metadata if provided
        if metadata:
            aggregated.update(metadata)
            
        return aggregated
        
    def compute_morphokinetic_timings(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Compute morphokinetic parameters from cell count trajectory.
        
        Key timings:
        - t2: Time to 2-cell stage
        - t3: Time to 3-cell stage
        - t4: Time to 4-cell stage
        - t5: Time to 5-cell stage
        - t8: Time to 8-cell stage
        - tM: Time to morula
        - tSB: Time to start blastocyst
        - tEB: Time to expanded blastocyst
        
        Args:
            df: DataFrame with frame features including 'cell_count' and 'time_hours'
            
        Returns:
            Dictionary of morphokinetic timings
        """
        timings = {}
        
        if 'cell_count' not in df.columns:
            logger.warning("No cell_count column found for timing computation")
            return self._get_default_timings()
            
        cell_counts = df['cell_count'].values
        time_hours = df['time_hours'].values
        
        # Detect developmental stages based on cell count
        stage_thresholds = {
            'time_to_2cell': 2,
            'time_to_3cell': 3,
            'time_to_4cell': 4,
            'time_to_5cell': 5,
            'time_to_8cell': 8,
            'time_to_morula': 16,  # Typically 16-32 cells
            'time_to_early_blastocyst': 60,  # Approximate, would use morphology in practice
            'time_to_expanded_blastocyst': 100
        }
        
        for timing_name, cell_threshold in stage_thresholds.items():
            # Find first frame where cell count reaches threshold
            indices = np.where(cell_counts >= cell_threshold)[0]
            
            if len(indices) > 0:
                timing_hour = time_hours[indices[0]]
                timings[timing_name] = float(timing_hour)
            else:
                # Stage not reached in sequence
                timings[timing_name] = -1.0
                
        # Compute derived timing intervals
        if timings.get('time_to_2cell', -1) > 0 and timings.get('time_to_4cell', -1) > 0:
            timings['cc2'] = timings['time_to_4cell'] - timings['time_to_2cell']  # 2nd cell cycle
        else:
            timings['cc2'] = -1.0
            
        if timings.get('time_to_4cell', -1) > 0 and timings.get('time_to_8cell', -1) > 0:
            timings['cc3'] = timings['time_to_8cell'] - timings['time_to_4cell']  # 3rd cell cycle
        else:
            timings['cc3'] = -1.0
            
        # Synchrony parameters (measure of division regularity)
        if timings.get('time_to_2cell', -1) > 0 and timings.get('time_to_3cell', -1) > 0:
            timings['s2'] = timings['time_to_3cell'] - timings['time_to_2cell']
        else:
            timings['s2'] = -1.0
            
        if timings.get('time_to_4cell', -1) > 0 and timings.get('time_to_5cell', -1) > 0:
            timings['s3'] = timings['time_to_5cell'] - timings['time_to_4cell']
        else:
            timings['s3'] = -1.0
            
        return timings
        
    def aggregate_morphological_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Aggregate morphological features across time using statistics.
        
        Args:
            df: DataFrame with frame features
            
        Returns:
            Dictionary of aggregated morphological features
        """
        aggregated = {}
        
        # Features to aggregate
        morphological_features = [
            'area', 'perimeter', 'circularity', 'eccentricity', 'solidity',
            'equivalent_diameter', 'major_axis_length', 'minor_axis_length',
            'zona_thickness'
        ]
        
        # Compute statistics for each feature
        statistics = ['mean', 'std', 'min', 'max']
        
        for feature in morphological_features:
            if feature in df.columns:
                for stat in statistics:
                    stat_name = f"{feature}_{stat}"
                    
                    if stat == 'mean':
                        aggregated[stat_name] = float(df[feature].mean())
                    elif stat == 'std':
                        aggregated[stat_name] = float(df[feature].std())
                    elif stat == 'min':
                        aggregated[stat_name] = float(df[feature].min())
                    elif stat == 'max':
                        aggregated[stat_name] = float(df[feature].max())
                        
        return aggregated
        
    def aggregate_quality_scores(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Aggregate embryo quality scores over time.
        
        Args:
            df: DataFrame with frame features
            
        Returns:
            Dictionary of aggregated quality scores
        """
        aggregated = {}
        
        quality_features = ['fragmentation_score', 'symmetry_score', 'granularity_score']
        
        for feature in quality_features:
            if feature in df.columns:
                values = df[feature].values
                
                # Mean and max scores
                aggregated[f"{feature}_mean"] = float(np.mean(values))
                aggregated[f"{feature}_max"] = float(np.max(values))
                aggregated[f"{feature}_min"] = float(np.min(values))
                
                # Trend analysis (increasing/decreasing over time)
                if len(values) > 2:
                    # Linear regression slope
                    time_indices = np.arange(len(values))
                    slope, _ = np.polyfit(time_indices, values, 1)
                    aggregated[f"{feature}_trend"] = float(slope)
                else:
                    aggregated[f"{feature}_trend"] = 0.0
                    
                # Variability (coefficient of variation)
                mean_val = np.mean(values)
                if mean_val > 0:
                    cv = np.std(values) / mean_val
                    aggregated[f"{feature}_cv"] = float(cv)
                else:
                    aggregated[f"{feature}_cv"] = 0.0
                    
        return aggregated
        
    def compute_dynamic_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Compute dynamic features related to growth and development rates.
        
        Args:
            df: DataFrame with frame features
            
        Returns:
            Dictionary of dynamic features
        """
        dynamic = {}
        
        if 'area' in df.columns and 'time_hours' in df.columns:
            area_values = df['area'].values
            time_values = df['time_hours'].values
            
            # Growth rate (change in area over time)
            if len(area_values) > 1:
                # Compute finite differences
                area_diff = np.diff(area_values)
                time_diff = np.diff(time_values)
                
                growth_rates = area_diff / (time_diff + 1e-7)
                
                dynamic['expansion_rate_mean'] = float(np.mean(growth_rates))
                dynamic['expansion_rate_std'] = float(np.std(growth_rates))
                dynamic['expansion_rate_max'] = float(np.max(growth_rates))
                
                # Total expansion (final - initial area)
                dynamic['total_expansion'] = float(area_values[-1] - area_values[0])
                
                # Relative expansion (percentage change)
                if area_values[0] > 0:
                    dynamic['relative_expansion'] = float((area_values[-1] - area_values[0]) / area_values[0])
                else:
                    dynamic['relative_expansion'] = 0.0
            else:
                dynamic['expansion_rate_mean'] = 0.0
                dynamic['expansion_rate_std'] = 0.0
                dynamic['expansion_rate_max'] = 0.0
                dynamic['total_expansion'] = 0.0
                dynamic['relative_expansion'] = 0.0
                
        # Division regularity
        if 'cell_count' in df.columns and 'time_hours' in df.columns:
            cell_counts = df['cell_count'].values
            time_values = df['time_hours'].values
            
            # Find division events (cell count increases)
            division_indices = np.where(np.diff(cell_counts) > 0)[0]
            
            if len(division_indices) > 1:
                division_times = time_values[division_indices]
                division_intervals = np.diff(division_times)
                
                dynamic['mean_division_interval'] = float(np.mean(division_intervals))
                dynamic['std_division_interval'] = float(np.std(division_intervals))
                
                # Division regularity (coefficient of variation)
                mean_interval = np.mean(division_intervals)
                if mean_interval > 0:
                    dynamic['division_regularity'] = float(np.std(division_intervals) / mean_interval)
                else:
                    dynamic['division_regularity'] = 0.0
            else:
                dynamic['mean_division_interval'] = 0.0
                dynamic['std_division_interval'] = 0.0
                dynamic['division_regularity'] = 0.0
                
        return dynamic
        
    def assess_sequence_quality(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Assess quality of the time-lapse sequence itself.
        
        Args:
            df: DataFrame with frame features
            
        Returns:
            Dictionary of sequence quality metrics
        """
        quality = {}
        
        # 1. Completeness (proportion of expected frames present)
        n_frames = len(df)
        quality['sequence_completeness'] = float(n_frames / self.expected_frames)
        
        # 2. Consistency (low variability in brightness/contrast across frames)
        if 'brightness' in df.columns:
            brightness_cv = df['brightness'].std() / (df['brightness'].mean() + 1e-7)
            quality['brightness_consistency'] = float(1.0 / (1.0 + brightness_cv))
        else:
            quality['brightness_consistency'] = 1.0
            
        if 'contrast' in df.columns:
            contrast_cv = df['contrast'].std() / (df['contrast'].mean() + 1e-7)
            quality['contrast_consistency'] = float(1.0 / (1.0 + contrast_cv))
        else:
            quality['contrast_consistency'] = 1.0
            
        # 3. Sharpness (average across sequence)
        if 'sharpness' in df.columns:
            quality['mean_sharpness'] = float(df['sharpness'].mean())
        else:
            quality['mean_sharpness'] = 0.0
            
        # 4. Overall sequence quality score (0-1)
        quality_components = [
            quality['sequence_completeness'],
            quality['brightness_consistency'],
            quality['contrast_consistency'],
            min(1.0, quality['mean_sharpness'] / 100.0)  # Normalize sharpness
        ]
        quality['overall_sequence_quality'] = float(np.mean(quality_components))
        
        return quality
        
    def _get_default_timings(self) -> Dict[str, float]:
        """Return default timing features when computation fails."""
        return {
            'time_to_2cell': -1.0,
            'time_to_3cell': -1.0,
            'time_to_4cell': -1.0,
            'time_to_5cell': -1.0,
            'time_to_8cell': -1.0,
            'time_to_morula': -1.0,
            'time_to_early_blastocyst': -1.0,
            'time_to_expanded_blastocyst': -1.0,
            'cc2': -1.0,
            'cc3': -1.0,
            's2': -1.0,
            's3': -1.0
        }
        
    def batch_aggregate(
        self,
        sequences_dir: Path,
        output_csv: str,
        metadata_csv: Optional[str] = None
    ):
        """
        Batch process multiple embryo sequences.
        
        Args:
            sequences_dir: Directory containing subdirectories for each embryo
            output_csv: Path to output CSV file
            metadata_csv: Optional CSV with metadata for each embryo
        """
        from feature_extractor import FeatureExtractor
        from image_processor import ImageProcessor
        
        sequences_dir = Path(sequences_dir)
        
        # Load metadata if provided
        metadata_dict = {}
        if metadata_csv:
            metadata_df = pd.read_csv(metadata_csv)
            metadata_dict = metadata_df.set_index('embryo_id').to_dict('index')
            
        # Initialize processors
        image_processor = ImageProcessor()
        feature_extractor = FeatureExtractor()
        
        # Process each embryo sequence
        all_aggregated = []
        
        embryo_dirs = [d for d in sequences_dir.iterdir() if d.is_dir()]
        logger.info(f"Processing {len(embryo_dirs)} embryo sequences...")
        
        for embryo_dir in embryo_dirs:
            embryo_id = embryo_dir.name
            logger.info(f"Processing embryo: {embryo_id}")
            
            try:
                # Load all frames
                frame_files = sorted(embryo_dir.glob("*.png"))
                
                if not frame_files:
                    logger.warning(f"No frames found for {embryo_id}")
                    continue
                    
                frame_features = []
                
                # Extract features from each frame
                for frame_file in frame_files:
                    image = image_processor.load_image(str(frame_file))
                    if image is None:
                        continue
                        
                    # Extract features
                    features = feature_extractor.extract_all_features(image)
                    frame_features.append(features)
                    
                if not frame_features:
                    logger.warning(f"No valid frames for {embryo_id}")
                    continue
                    
                # Get metadata for this embryo
                embryo_metadata = metadata_dict.get(embryo_id, {})
                
                # Aggregate features
                aggregated = self.aggregate_sequence(
                    frame_features,
                    embryo_id,
                    metadata=embryo_metadata
                )
                
                all_aggregated.append(aggregated)
                
            except Exception as e:
                logger.error(f"Error processing {embryo_id}: {e}")
                continue
                
        # Save to CSV
        if all_aggregated:
            output_df = pd.DataFrame(all_aggregated)
            output_df.to_csv(output_csv, index=False)
            logger.info(f"Saved aggregated features for {len(all_aggregated)} embryos to {output_csv}")
        else:
            logger.error("No embryos successfully processed")


def main():
    """Example usage of TemporalAggregator."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Aggregate time-lapse embryo sequences")
    parser.add_argument("--input-dir", required=True, help="Directory with embryo subdirectories")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--metadata", help="Optional metadata CSV")
    
    args = parser.parse_args()
    
    aggregator = TemporalAggregator()
    aggregator.batch_aggregate(
        sequences_dir=Path(args.input_dir),
        output_csv=args.output,
        metadata_csv=args.metadata
    )


if __name__ == "__main__":
    main()
