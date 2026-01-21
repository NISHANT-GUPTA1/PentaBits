"""
Google Cloud Storage Uploader

Handles uploading embryo data to GCS with proper structure:
- Organizes images and CSV files
- Creates dataset manifests for AutoML
- Manages batch uploads with retry logic
- Validates uploaded data
"""

from google.cloud import storage
from pathlib import Path
import logging
from typing import List, Optional
import yaml
from tqdm import tqdm
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GCSUploader:
    """
    Upload embryo analysis data to Google Cloud Storage.
    
    Structure:
    gs://bucket/embryo-data/
        ├── vision_training/
        │   ├── images/
        │   └── vision_train.csv
        ├── tabular_training/
        │   └── tabular_train.csv
        └── inference/
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize GCS client with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.project_id = self.config['gcp']['project_id']
        self.bucket_name = self.config['storage']['bucket_name']
        self.data_prefix = self.config['storage']['data_prefix']
        
        # Initialize GCS client
        self.client = storage.Client(project=self.project_id)
        self.bucket = self.client.bucket(self.bucket_name)
        
        logger.info(f"GCSUploader initialized for bucket: {self.bucket_name}")
        
    def create_bucket_if_not_exists(self, location: str = "US"):
        """
        Create GCS bucket if it doesn't exist.
        
        Args:
            location: GCS bucket location
        """
        try:
            self.bucket = self.client.get_bucket(self.bucket_name)
            logger.info(f"Bucket {self.bucket_name} already exists")
        except Exception:
            logger.info(f"Creating bucket {self.bucket_name}...")
            self.bucket = self.client.create_bucket(
                self.bucket_name,
                location=location
            )
            logger.info(f"Bucket {self.bucket_name} created successfully")
            
    def upload_file(
        self,
        local_path: str,
        gcs_path: str,
        max_retries: int = 3
    ) -> bool:
        """
        Upload a single file to GCS with retry logic.
        
        Args:
            local_path: Local file path
            gcs_path: GCS destination path (relative to bucket)
            max_retries: Maximum number of retry attempts
            
        Returns:
            True if successful, False otherwise
        """
        local_path = Path(local_path)
        
        if not local_path.exists():
            logger.error(f"Local file not found: {local_path}")
            return False
            
        blob = self.bucket.blob(gcs_path)
        
        for attempt in range(max_retries):
            try:
                blob.upload_from_filename(str(local_path))
                logger.debug(f"Uploaded: {local_path} -> gs://{self.bucket_name}/{gcs_path}")
                return True
                
            except Exception as e:
                logger.warning(f"Upload failed (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    logger.error(f"Failed to upload {local_path} after {max_retries} attempts")
                    return False
                    
    def upload_directory(
        self,
        local_dir: str,
        gcs_prefix: str,
        file_pattern: str = "*",
        recursive: bool = True
    ) -> int:
        """
        Upload entire directory to GCS.
        
        Args:
            local_dir: Local directory path
            gcs_prefix: GCS prefix (folder) for uploaded files
            file_pattern: Glob pattern for files to upload
            recursive: Whether to upload subdirectories
            
        Returns:
            Number of files successfully uploaded
        """
        local_dir = Path(local_dir)
        
        if not local_dir.exists():
            logger.error(f"Local directory not found: {local_dir}")
            return 0
            
        # Find files to upload
        if recursive:
            files = list(local_dir.rglob(file_pattern))
        else:
            files = list(local_dir.glob(file_pattern))
            
        files = [f for f in files if f.is_file()]
        
        if not files:
            logger.warning(f"No files found matching pattern: {file_pattern}")
            return 0
            
        logger.info(f"Uploading {len(files)} files from {local_dir}...")
        
        uploaded_count = 0
        
        with tqdm(total=len(files), desc="Uploading files") as pbar:
            for file_path in files:
                # Compute relative path
                relative_path = file_path.relative_to(local_dir)
                gcs_path = f"{gcs_prefix}/{relative_path}".replace("\\", "/")
                
                if self.upload_file(str(file_path), gcs_path):
                    uploaded_count += 1
                    
                pbar.update(1)
                
        logger.info(f"Successfully uploaded {uploaded_count}/{len(files)} files")
        return uploaded_count
        
    def upload_vision_training_data(
        self,
        images_dir: str,
        csv_path: str
    ) -> bool:
        """
        Upload AutoML Vision training data.
        
        Args:
            images_dir: Directory containing training images
            csv_path: Path to vision_train.csv
            
        Returns:
            True if successful
        """
        logger.info("Uploading AutoML Vision training data...")
        
        # Upload images
        images_prefix = f"{self.data_prefix}/vision_training/images"
        image_count = self.upload_directory(
            local_dir=images_dir,
            gcs_prefix=images_prefix,
            file_pattern="*.png"
        )
        
        if image_count == 0:
            logger.error("No images uploaded")
            return False
            
        # Upload CSV manifest
        csv_gcs_path = f"{self.data_prefix}/vision_training/vision_train.csv"
        if not self.upload_file(csv_path, csv_gcs_path):
            logger.error("Failed to upload vision training CSV")
            return False
            
        logger.info("Vision training data uploaded successfully")
        return True
        
    def upload_tabular_training_data(
        self,
        csv_path: str
    ) -> bool:
        """
        Upload AutoML Tabular training data.
        
        Args:
            csv_path: Path to tabular_train.csv
            
        Returns:
            True if successful
        """
        logger.info("Uploading AutoML Tabular training data...")
        
        csv_gcs_path = f"{self.data_prefix}/tabular_training/tabular_train.csv"
        
        if self.upload_file(csv_path, csv_gcs_path):
            logger.info("Tabular training data uploaded successfully")
            return True
        else:
            logger.error("Failed to upload tabular training CSV")
            return False
            
    def list_files(self, prefix: str, max_results: int = 1000) -> List[str]:
        """
        List files in GCS bucket with given prefix.
        
        Args:
            prefix: GCS prefix to list
            max_results: Maximum number of results
            
        Returns:
            List of blob names
        """
        blobs = self.client.list_blobs(
            self.bucket_name,
            prefix=prefix,
            max_results=max_results
        )
        
        return [blob.name for blob in blobs]
        
    def download_file(
        self,
        gcs_path: str,
        local_path: str
    ) -> bool:
        """
        Download file from GCS.
        
        Args:
            gcs_path: GCS path (relative to bucket)
            local_path: Local destination path
            
        Returns:
            True if successful
        """
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        
        blob = self.bucket.blob(gcs_path)
        
        try:
            blob.download_to_filename(str(local_path))
            logger.info(f"Downloaded: gs://{self.bucket_name}/{gcs_path} -> {local_path}")
            return True
        except Exception as e:
            logger.error(f"Download failed: {e}")
            return False
            
    def get_gcs_uri(self, gcs_path: str) -> str:
        """
        Get full GCS URI for a path.
        
        Args:
            gcs_path: Relative path in bucket
            
        Returns:
            Full gs:// URI
        """
        return f"gs://{self.bucket_name}/{gcs_path}"
        
    def validate_upload(
        self,
        local_files: List[str],
        gcs_prefix: str
    ) -> bool:
        """
        Validate that all local files were uploaded to GCS.
        
        Args:
            local_files: List of local file paths
            gcs_prefix: GCS prefix where files were uploaded
            
        Returns:
            True if all files are present in GCS
        """
        logger.info("Validating uploads...")
        
        # Get list of files in GCS
        gcs_files = set(self.list_files(gcs_prefix))
        
        missing_files = []
        
        for local_file in local_files:
            local_path = Path(local_file)
            expected_gcs_path = f"{gcs_prefix}/{local_path.name}"
            
            if expected_gcs_path not in gcs_files:
                missing_files.append(local_file)
                
        if missing_files:
            logger.error(f"Missing {len(missing_files)} files in GCS:")
            for f in missing_files[:10]:  # Show first 10
                logger.error(f"  - {f}")
            return False
        else:
            logger.info("All files validated successfully")
            return True


def main():
    """Example usage of GCSUploader."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Upload embryo data to GCS")
    parser.add_argument("--create-bucket", action="store_true", help="Create bucket if not exists")
    parser.add_argument("--upload-vision", action="store_true", help="Upload vision training data")
    parser.add_argument("--upload-tabular", action="store_true", help="Upload tabular training data")
    parser.add_argument("--images-dir", help="Directory with training images")
    parser.add_argument("--vision-csv", help="Path to vision_train.csv")
    parser.add_argument("--tabular-csv", help="Path to tabular_train.csv")
    
    args = parser.parse_args()
    
    uploader = GCSUploader()
    
    if args.create_bucket:
        uploader.create_bucket_if_not_exists()
        
    if args.upload_vision:
        if not args.images_dir or not args.vision_csv:
            logger.error("--images-dir and --vision-csv required for vision upload")
            return
            
        success = uploader.upload_vision_training_data(
            images_dir=args.images_dir,
            csv_path=args.vision_csv
        )
        
        if success:
            logger.info("Vision data upload completed")
        else:
            logger.error("Vision data upload failed")
            
    if args.upload_tabular:
        if not args.tabular_csv:
            logger.error("--tabular-csv required for tabular upload")
            return
            
        success = uploader.upload_tabular_training_data(
            csv_path=args.tabular_csv
        )
        
        if success:
            logger.info("Tabular data upload completed")
        else:
            logger.error("Tabular data upload failed")


if __name__ == "__main__":
    main()
