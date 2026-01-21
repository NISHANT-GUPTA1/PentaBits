#!/bin/bash

# Setup GCS buckets and structure for embryo analysis system

set -e

# Load configuration
PROJECT_ID="your-gcp-project-id"
REGION="us-central1"
BUCKET_NAME="your-embryo-bucket"

echo "========================================"
echo "Setting up GCS for Embryo Analysis"
echo "========================================"
echo ""
echo "Project: $PROJECT_ID"
echo "Region: $REGION"
echo "Bucket: $BUCKET_NAME"
echo ""

# Check if bucket exists
if gsutil ls -b gs://$BUCKET_NAME 2>/dev/null; then
    echo "✓ Bucket gs://$BUCKET_NAME already exists"
else
    echo "Creating GCS bucket..."
    gsutil mb -p $PROJECT_ID -c STANDARD -l $REGION gs://$BUCKET_NAME
    echo "✓ Bucket created"
fi

# Create directory structure
echo ""
echo "Creating directory structure..."

gsutil -m cp /dev/null gs://$BUCKET_NAME/embryo-data/.keep
gsutil -m cp /dev/null gs://$BUCKET_NAME/embryo-data/vision_training/.keep
gsutil -m cp /dev/null gs://$BUCKET_NAME/embryo-data/vision_training/images/.keep
gsutil -m cp /dev/null gs://$BUCKET_NAME/embryo-data/tabular_training/.keep
gsutil -m cp /dev/null gs://$BUCKET_NAME/embryo-data/inference/.keep
gsutil -m cp /dev/null gs://$BUCKET_NAME/embryo-data/models/.keep
gsutil -m cp /dev/null gs://$BUCKET_NAME/logs/.keep

echo "✓ Directory structure created"

# Set lifecycle policy (optional - auto-delete old files after 365 days)
echo ""
echo "Setting lifecycle policy..."

cat > /tmp/lifecycle.json <<EOF
{
  "lifecycle": {
    "rule": [
      {
        "action": {"type": "Delete"},
        "condition": {
          "age": 365,
          "matchesPrefix": ["logs/"]
        }
      }
    ]
  }
}
EOF

gsutil lifecycle set /tmp/lifecycle.json gs://$BUCKET_NAME
rm /tmp/lifecycle.json

echo "✓ Lifecycle policy set"

# Enable versioning (recommended for data integrity)
echo ""
echo "Enabling versioning..."
gsutil versioning set on gs://$BUCKET_NAME
echo "✓ Versioning enabled"

# List structure
echo ""
echo "Bucket structure:"
gsutil ls -r gs://$BUCKET_NAME/

echo ""
echo "========================================"
echo "GCS Setup Complete!"
echo "========================================"
echo ""
echo "Next steps:"
echo "1. Update config/config.yaml with bucket name"
echo "2. Run: python scripts/preprocess_data.py"
echo "3. Run: python src/gcs/uploader.py --create-bucket --upload-vision"
