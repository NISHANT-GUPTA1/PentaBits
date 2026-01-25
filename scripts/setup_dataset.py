"""
Setup script for folder-based embryo dataset structure
Works when train/ and test/ folders are organized by class (0, 1)
"""

import pandas as pd
from pathlib import Path
import shutil
import argparse


def setup_folder_based_dataset(train_dir, output_images_dir, output_csv):
    """
    Convert folder-based dataset to project format
    
    Structure:
        train/
            0/  (not good)
            1/  (good)
    """
    
    train_path = Path(train_dir)
    
    # Check if folders exist
    class_0_dir = train_path / '0'
    class_1_dir = train_path / '1'
    
    if not class_0_dir.exists() or not class_1_dir.exists():
        print(f"❌ Error: Expected structure not found!")
        print(f"Expected:")
        print(f"  {train_dir}/")
        print(f"    ├── 0/  (not good embryos)")
        print(f"    └── 1/  (good embryos)")
        return None
    
    print(f"Found class folders:")
    print(f"  Class 0 (not good): {class_0_dir}")
    print(f"  Class 1 (good): {class_1_dir}")
    
    # Create output directory
    output_path = Path(output_images_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Process images
    data = []
    counter = 0
    
    # Process class 0 (not good)
    print(f"\nProcessing Class 0 (not good)...")
    class_0_count = 0
    for img_path in class_0_dir.glob('*.*'):
        if img_path.suffix.lower() not in ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']:
            continue
        
        # Determine day from filename
        day = 'D3' if img_path.name.startswith('D3') else 'D5'
        
        # Create new filename
        new_name = f"embryo_{day}_notgood_{counter:05d}{img_path.suffix.lower()}"
        dest_path = output_path / new_name
        
        # Copy image
        shutil.copy(img_path, dest_path)
        
        # Add to data
        data.append({
            'image_name': new_name,
            'label': 'not_good',
            'patient_id': f'patient_{counter // 10}',
            'day': day,
            'original_filename': img_path.name,
            'class': 0
        })
        
        counter += 1
        class_0_count += 1
        
        if class_0_count % 50 == 0:
            print(f"  Processed {class_0_count} images...")
    
    print(f"  Total Class 0: {class_0_count} images")
    
    # Process class 1 (good)
    print(f"\nProcessing Class 1 (good)...")
    class_1_count = 0
    for img_path in class_1_dir.glob('*.*'):
        if img_path.suffix.lower() not in ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']:
            continue
        
        # Determine day from filename
        day = 'D3' if img_path.name.startswith('D3') else 'D5'
        
        # Create new filename
        new_name = f"embryo_{day}_good_{counter:05d}{img_path.suffix.lower()}"
        dest_path = output_path / new_name
        
        # Copy image
        shutil.copy(img_path, dest_path)
        
        # Add to data
        data.append({
            'image_name': new_name,
            'label': 'good',
            'patient_id': f'patient_{counter // 10}',
            'day': day,
            'original_filename': img_path.name,
            'class': 1
        })
        
        counter += 1
        class_1_count += 1
        
        if class_1_count % 50 == 0:
            print(f"  Processed {class_1_count} images...")
    
    print(f"  Total Class 1: {class_1_count} images")
    
    # Create DataFrame
    result_df = pd.DataFrame(data)
    
    if len(result_df) == 0:
        print("❌ No images found!")
        return None
    
    # Save CSV
    result_df.to_csv(output_csv, index=False)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"✅ DATASET SETUP COMPLETE")
    print(f"{'='*60}")
    print(f"Total images processed: {len(result_df)}")
    print(f"Output images: {output_images_dir}")
    print(f"Output CSV: {output_csv}")
    
    print(f"\n📊 Label Distribution:")
    print(result_df['label'].value_counts())
    
    print(f"\n📅 Day Distribution:")
    print(result_df['day'].value_counts())
    
    print(f"\n📊 Class Distribution (by day):")
    print(pd.crosstab(result_df['day'], result_df['label']))
    
    print(f"\n✅ Ready for training!")
    print(f"\nNext steps:")
    print(f"1. Review images in: {output_images_dir}")
    print(f"2. Check labels in: {output_csv}")
    print(f"3. Train locally:")
    print(f"   python scripts/train_local.py --images-dir {output_images_dir} --vision-labels {output_csv}")
    print(f"4. OR upload to Colab for FREE GPU training (recommended)")
    
    return result_df


def main():
    parser = argparse.ArgumentParser(
        description='Setup folder-based embryo dataset (train/0, train/1)'
    )
    parser.add_argument(
        '--train-dir',
        type=str,
        default='train',
        help='Path to train directory containing 0/ and 1/ subfolders'
    )
    parser.add_argument(
        '--output-images',
        type=str,
        default='data/processed/static',
        help='Output directory for images'
    )
    parser.add_argument(
        '--output-csv',
        type=str,
        default='data/metadata/static_labels.csv',
        help='Output CSV file path'
    )
    
    args = parser.parse_args()
    
    # Create metadata directory
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    
    # Setup dataset
    result = setup_folder_based_dataset(
        args.train_dir,
        args.output_images,
        args.output_csv
    )
    
    if result is not None:
        print(f"\n🎉 Success! Dataset is ready for training.")
        print(f"\n💡 Tip: Compress data for Colab upload:")
        print(f"   Compress-Archive -Path data\\processed, data\\metadata -DestinationPath embryo_data.zip")


if __name__ == '__main__':
    main()
