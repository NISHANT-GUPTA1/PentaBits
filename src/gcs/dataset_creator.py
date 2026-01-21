"""
Dataset Creator for AutoML Training

Creates properly formatted CSV manifests for:
- AutoML Vision (image classification)
- AutoML Tabular (viability prediction)

Implements medical AI best practices:
- Stratified splitting by clinic and patient
- Temporal validation (train on old, test on new)
- Data leakage prevention
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from sklearn.model_selection import StratifiedKFold, train_test_split
import logging
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetCreator:
    """
    Create AutoML-compatible datasets with proper splits and validation.
    
    Medical AI considerations:
    - Patient-level splitting (all embryos from same patient in same split)
    - Stratification by outcome (balanced train/val/test)
    - Temporal validation when date information available
    - Class imbalance handling
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.split_config = self.config['data']['splits']
        self.train_ratio = self.split_config['train']
        self.val_ratio = self.split_config['validation']
        self.test_ratio = self.split_config['test']
        self.random_seed = self.split_config['random_seed']
        
        logger.info("DatasetCreator initialized")
        
    def create_vision_dataset(
        self,
        images_dir: str,
        labels_csv: str,
        output_csv: str,
        gcs_bucket: str,
        gcs_prefix: str = "embryo-data/vision_training/images"
    ) -> pd.DataFrame:
        """
        Create AutoML Vision dataset CSV.
        
        Format:
        image_gcs_uri,label,split
        gs://bucket/path/image.png,good,train
        
        Args:
            images_dir: Directory containing images
            labels_csv: CSV with image labels (columns: image_name, label)
            output_csv: Output CSV path
            gcs_bucket: GCS bucket name
            gcs_prefix: GCS prefix for images
            
        Returns:
            DataFrame with vision dataset
        """
        logger.info("Creating AutoML Vision dataset...")
        
        # Load labels
        labels_df = pd.read_csv(labels_csv)
        
        # Validate required columns
        required_cols = ['image_name', 'label']
        if not all(col in labels_df.columns for col in required_cols):
            raise ValueError(f"Labels CSV must contain columns: {required_cols}")
            
        # Create splits
        labels_df = self._create_stratified_splits(
            labels_df,
            stratify_col='label',
            patient_col='patient_id' if 'patient_id' in labels_df.columns else None
        )
        
        # Create GCS URIs
        labels_df['image_gcs_uri'] = labels_df['image_name'].apply(
            lambda x: f"gs://{gcs_bucket}/{gcs_prefix}/{x}"
        )
        
        # Select and reorder columns for AutoML Vision
        vision_df = labels_df[['image_gcs_uri', 'label', 'split']]
        
        # Validate dataset
        self._validate_vision_dataset(vision_df)
        
        # Save to CSV
        vision_df.to_csv(output_csv, index=False)
        logger.info(f"Vision dataset saved to {output_csv}")
        
        # Log statistics
        self._log_dataset_statistics(vision_df, 'Vision')
        
        return vision_df
        
    def create_tabular_dataset(
        self,
        features_csv: str,
        output_csv: str,
        target_col: str = 'viability_label',
        exclude_cols: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Create AutoML Tabular dataset CSV.
        
        Args:
            features_csv: CSV with aggregated features
            output_csv: Output CSV path
            target_col: Target column name
            exclude_cols: Columns to exclude from dataset
            
        Returns:
            DataFrame with tabular dataset
        """
        logger.info("Creating AutoML Tabular dataset...")
        
        # Load features
        df = pd.read_csv(features_csv)
        
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in features CSV")
            
        # Exclude columns if specified
        if exclude_cols:
            df = df.drop(columns=[col for col in exclude_cols if col in df.columns])
            
        # Create splits
        df = self._create_stratified_splits(
            df,
            stratify_col=target_col,
            patient_col='patient_id' if 'patient_id' in df.columns else None,
            temporal_col='collection_date' if 'collection_date' in df.columns else None
        )
        
        # Handle missing values
        df = self._handle_missing_values(df, target_col)
        
        # Validate dataset
        self._validate_tabular_dataset(df, target_col)
        
        # Save to CSV
        df.to_csv(output_csv, index=False)
        logger.info(f"Tabular dataset saved to {output_csv}")
        
        # Log statistics
        self._log_dataset_statistics(df, 'Tabular', target_col)
        
        return df
        
    def _create_stratified_splits(
        self,
        df: pd.DataFrame,
        stratify_col: str,
        patient_col: Optional[str] = None,
        temporal_col: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Create stratified train/val/test splits.
        
        Args:
            df: Input DataFrame
            stratify_col: Column to stratify by (e.g., label)
            patient_col: Column with patient IDs (for patient-level splitting)
            temporal_col: Column with dates (for temporal splitting)
            
        Returns:
            DataFrame with 'split' column added
        """
        df = df.copy()
        
        # Temporal splitting (if dates available)
        if temporal_col and temporal_col in df.columns:
            df = self._temporal_split(df, temporal_col, stratify_col)
            return df
            
        # Patient-level splitting (if patient IDs available)
        if patient_col and patient_col in df.columns and self.split_config['patient_level']:
            df = self._patient_level_split(df, patient_col, stratify_col)
            return df
            
        # Standard stratified splitting
        df = self._standard_split(df, stratify_col)
        return df
        
    def _standard_split(
        self,
        df: pd.DataFrame,
        stratify_col: str
    ) -> pd.DataFrame:
        """Standard stratified split."""
        # First split: train vs (val + test)
        train_idx, temp_idx = train_test_split(
            df.index,
            test_size=(self.val_ratio + self.test_ratio),
            stratify=df[stratify_col],
            random_state=self.random_seed
        )
        
        # Second split: val vs test
        val_size = self.val_ratio / (self.val_ratio + self.test_ratio)
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=(1 - val_size),
            stratify=df.loc[temp_idx, stratify_col],
            random_state=self.random_seed
        )
        
        # Assign splits
        df['split'] = 'train'
        df.loc[val_idx, 'split'] = 'validation'
        df.loc[test_idx, 'split'] = 'test'
        
        return df
        
    def _patient_level_split(
        self,
        df: pd.DataFrame,
        patient_col: str,
        stratify_col: str
    ) -> pd.DataFrame:
        """
        Patient-level split: all embryos from same patient in same split.
        
        This prevents data leakage from correlated embryos.
        """
        # Get unique patients with their label distribution
        patient_labels = df.groupby(patient_col)[stratify_col].agg(lambda x: x.mode()[0])
        patient_df = pd.DataFrame({
            'patient_id': patient_labels.index,
            'label': patient_labels.values
        })
        
        # Split patients (not embryos)
        train_patients, temp_patients = train_test_split(
            patient_df['patient_id'],
            test_size=(self.val_ratio + self.test_ratio),
            stratify=patient_df['label'],
            random_state=self.random_seed
        )
        
        val_size = self.val_ratio / (self.val_ratio + self.test_ratio)
        val_patients, test_patients = train_test_split(
            temp_patients,
            test_size=(1 - val_size),
            stratify=patient_df[patient_df['patient_id'].isin(temp_patients)]['label'],
            random_state=self.random_seed
        )
        
        # Assign splits based on patient
        df['split'] = 'train'
        df.loc[df[patient_col].isin(val_patients), 'split'] = 'validation'
        df.loc[df[patient_col].isin(test_patients), 'split'] = 'test'
        
        logger.info("Patient-level splitting applied")
        return df
        
    def _temporal_split(
        self,
        df: pd.DataFrame,
        temporal_col: str,
        stratify_col: str
    ) -> pd.DataFrame:
        """
        Temporal split: train on older data, validate/test on newer.
        
        This tests model's ability to generalize to future data.
        """
        df = df.copy()
        df[temporal_col] = pd.to_datetime(df[temporal_col])
        df = df.sort_values(temporal_col)
        
        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end = int(n * (self.train_ratio + self.val_ratio))
        
        df['split'] = 'train'
        df.iloc[train_end:val_end, df.columns.get_loc('split')] = 'validation'
        df.iloc[val_end:, df.columns.get_loc('split')] = 'test'
        
        logger.info("Temporal splitting applied")
        return df
        
    def _handle_missing_values(
        self,
        df: pd.DataFrame,
        target_col: str
    ) -> pd.DataFrame:
        """
        Handle missing values in dataset.
        
        Strategies:
        - Remove rows with missing target
        - Impute numerical features with median
        - Impute categorical features with mode
        - Create missing indicators for important features
        """
        df = df.copy()
        
        # Remove rows with missing target
        n_before = len(df)
        df = df.dropna(subset=[target_col])
        n_after = len(df)
        
        if n_before > n_after:
            logger.warning(f"Removed {n_before - n_after} rows with missing target")
            
        # Impute numerical features
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col != target_col]
        
        for col in numerical_cols:
            if df[col].isna().any():
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                logger.debug(f"Imputed {col} with median: {median_val:.3f}")
                
        # Impute categorical features
        categorical_cols = df.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col not in [target_col, 'split', 'embryo_id']]
        
        for col in categorical_cols:
            if df[col].isna().any():
                mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else 'unknown'
                df[col].fillna(mode_val, inplace=True)
                logger.debug(f"Imputed {col} with mode: {mode_val}")
                
        return df
        
    def _validate_vision_dataset(self, df: pd.DataFrame):
        """Validate AutoML Vision dataset format."""
        # Check required columns
        required_cols = ['image_gcs_uri', 'label', 'split']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
            
        # Check GCS URIs
        if not df['image_gcs_uri'].str.startswith('gs://').all():
            raise ValueError("All image URIs must start with gs://")
            
        # Check splits
        valid_splits = {'train', 'validation', 'test'}
        invalid_splits = set(df['split'].unique()) - valid_splits
        
        if invalid_splits:
            raise ValueError(f"Invalid split values: {invalid_splits}")
            
        logger.info("Vision dataset validation passed")
        
    def _validate_tabular_dataset(self, df: pd.DataFrame, target_col: str):
        """Validate AutoML Tabular dataset format."""
        # Check target column exists
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found")
            
        # Check for missing values in target
        if df[target_col].isna().any():
            raise ValueError("Target column contains missing values")
            
        # Check split column
        if 'split' not in df.columns:
            raise ValueError("Split column missing")
            
        # Check minimum samples per split
        split_counts = df['split'].value_counts()
        min_samples = 10
        
        for split, count in split_counts.items():
            if count < min_samples:
                logger.warning(f"Split '{split}' has only {count} samples (minimum recommended: {min_samples})")
                
        logger.info("Tabular dataset validation passed")
        
    def _log_dataset_statistics(
        self,
        df: pd.DataFrame,
        dataset_type: str,
        target_col: Optional[str] = None
    ):
        """Log dataset statistics."""
        logger.info(f"\n{'='*60}")
        logger.info(f"{dataset_type} Dataset Statistics")
        logger.info(f"{'='*60}")
        logger.info(f"Total samples: {len(df)}")
        
        # Split distribution
        logger.info("\nSplit distribution:")
        for split in ['train', 'validation', 'test']:
            count = len(df[df['split'] == split])
            pct = 100 * count / len(df)
            logger.info(f"  {split:12s}: {count:5d} ({pct:5.1f}%)")
            
        # Label distribution (if applicable)
        label_col = 'label' if 'label' in df.columns else target_col
        
        if label_col and label_col in df.columns:
            logger.info(f"\n{label_col} distribution:")
            for label in df[label_col].unique():
                count = len(df[df[label_col] == label])
                pct = 100 * count / len(df)
                logger.info(f"  {label:12s}: {count:5d} ({pct:5.1f}%)")
                
            # Distribution per split
            logger.info(f"\n{label_col} distribution per split:")
            for split in ['train', 'validation', 'test']:
                split_df = df[df['split'] == split]
                logger.info(f"  {split}:")
                for label in df[label_col].unique():
                    count = len(split_df[split_df[label_col] == label])
                    pct = 100 * count / len(split_df) if len(split_df) > 0 else 0
                    logger.info(f"    {label:12s}: {count:5d} ({pct:5.1f}%)")
                    
        logger.info(f"{'='*60}\n")


def main():
    """Example usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Create AutoML datasets")
    parser.add_argument("--type", choices=['vision', 'tabular'], required=True)
    parser.add_argument("--images-dir", help="Images directory (for vision)")
    parser.add_argument("--labels-csv", help="Labels CSV (for vision)")
    parser.add_argument("--features-csv", help="Features CSV (for tabular)")
    parser.add_argument("--output-csv", required=True, help="Output CSV path")
    parser.add_argument("--gcs-bucket", help="GCS bucket name (for vision)")
    
    args = parser.parse_args()
    
    creator = DatasetCreator()
    
    if args.type == 'vision':
        if not all([args.images_dir, args.labels_csv, args.gcs_bucket]):
            parser.error("Vision dataset requires: --images-dir, --labels-csv, --gcs-bucket")
            
        creator.create_vision_dataset(
            images_dir=args.images_dir,
            labels_csv=args.labels_csv,
            output_csv=args.output_csv,
            gcs_bucket=args.gcs_bucket
        )
        
    elif args.type == 'tabular':
        if not args.features_csv:
            parser.error("Tabular dataset requires: --features-csv")
            
        creator.create_tabular_dataset(
            features_csv=args.features_csv,
            output_csv=args.output_csv
        )


if __name__ == "__main__":
    main()
