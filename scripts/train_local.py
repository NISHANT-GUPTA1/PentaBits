"""
Local Training Script - CPU/GPU Compatible
Trains vision and tabular models without Google Cloud AutoML
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
import pickle

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.preprocessing.image_processor import ImageProcessor


def build_vision_model(input_shape=(224, 224, 3), num_classes=2):
    """Build EfficientNet-based vision model"""
    print("Building vision model...")
    
    # Use EfficientNetB0 as backbone
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape
    )
    
    # Freeze base model layers initially
    base_model.trainable = False
    
    # Add classification head
    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def build_tabular_model(input_dim, num_classes=2):
    """Build neural network for tabular data"""
    print("Building tabular model...")
    
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def load_vision_data(images_dir, labels_csv):
    """Load and preprocess vision data"""
    print(f"Loading vision data from {images_dir}...")
    
    df = pd.read_csv(labels_csv)
    processor = ImageProcessor()
    
    images = []
    labels = []
    
    for idx, row in df.iterrows():
        img_path = os.path.join(images_dir, row['image_name'])
        if not os.path.exists(img_path):
            print(f"Warning: {img_path} not found, skipping...")
            continue
            
        image = processor.load_image(img_path)
        if image is None:
            continue
            
        # Preprocess
        image = processor.preprocess(image, resize=True, normalize=True, target_size=(224, 224))
        
        images.append(image)
        labels.append(1 if row['label'] == 'good' else 0)
        
        if (idx + 1) % 100 == 0:
            print(f"Loaded {idx + 1}/{len(df)} images")
    
    return np.array(images), np.array(labels)


def load_tabular_data(csv_path):
    """Load tabular data"""
    print(f"Loading tabular data from {csv_path}...")
    
    df = pd.read_csv(csv_path)
    
    # Identify feature columns (exclude ID and target columns)
    exclude_cols = ['embryo_id', 'patient_id', 'viability_label', 'split']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols].values
    y = df['viability_label'].map({'viable': 1, 'non_viable': 0}).values
    
    return X, y, feature_cols


def train_vision_model(images_dir, labels_csv, output_dir, epochs=20, batch_size=32):
    """Train vision model locally"""
    print("\n" + "="*60)
    print("TRAINING VISION MODEL")
    print("="*60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    X, y = load_vision_data(images_dir, labels_csv)
    print(f"Loaded {len(X)} images")
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train: {len(X_train)}, Validation: {len(X_val)}")
    
    # Build model
    model = build_vision_model()
    print(model.summary())
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7
        ),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(output_dir, 'vision_model_best.h5'),
            monitor='val_accuracy',
            save_best_only=True
        )
    ]
    
    # Train
    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    val_pred = model.predict(X_val)
    val_pred_classes = np.argmax(val_pred, axis=1)
    
    accuracy = accuracy_score(y_val, val_pred_classes)
    auc = roc_auc_score(y_val, val_pred[:, 1])
    
    print("\n" + "="*60)
    print("VISION MODEL RESULTS")
    print("="*60)
    print(f"Validation Accuracy: {accuracy:.4f}")
    print(f"Validation AUC: {auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_val, val_pred_classes, target_names=['not_good', 'good']))
    
    # Save model
    model_path = os.path.join(output_dir, 'vision_model_final.h5')
    model.save(model_path)
    print(f"\nModel saved to: {model_path}")
    
    return model, history


def train_tabular_model(csv_path, output_dir, epochs=50, batch_size=32):
    """Train tabular model locally"""
    print("\n" + "="*60)
    print("TRAINING TABULAR MODEL")
    print("="*60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    X, y, feature_cols = load_tabular_data(csv_path)
    print(f"Loaded {len(X)} samples with {len(feature_cols)} features")
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train: {len(X_train)}, Validation: {len(X_val)}")
    
    # Build model
    model = build_tabular_model(input_dim=X.shape[1])
    print(model.summary())
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        ),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(output_dir, 'tabular_model_best.h5'),
            monitor='val_accuracy',
            save_best_only=True
        )
    ]
    
    # Train
    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    val_pred = model.predict(X_val)
    val_pred_classes = np.argmax(val_pred, axis=1)
    
    accuracy = accuracy_score(y_val, val_pred_classes)
    auc = roc_auc_score(y_val, val_pred[:, 1])
    
    print("\n" + "="*60)
    print("TABULAR MODEL RESULTS")
    print("="*60)
    print(f"Validation Accuracy: {accuracy:.4f}")
    print(f"Validation AUC: {auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_val, val_pred_classes, target_names=['non_viable', 'viable']))
    
    # Save model
    model_path = os.path.join(output_dir, 'tabular_model_final.h5')
    model.save(model_path)
    print(f"\nModel saved to: {model_path}")
    
    # Save feature names
    with open(os.path.join(output_dir, 'feature_names.pkl'), 'wb') as f:
        pickle.dump(feature_cols, f)
    
    return model, history


def main():
    parser = argparse.ArgumentParser(description='Train models locally')
    parser.add_argument('--stage', choices=['vision', 'tabular', 'both'], default='both',
                       help='Which model to train')
    parser.add_argument('--images-dir', type=str, default='data/processed/static',
                       help='Directory containing processed images')
    parser.add_argument('--vision-labels', type=str, default='data/metadata/static_labels.csv',
                       help='CSV file with image labels')
    parser.add_argument('--tabular-csv', type=str, default='data/processed/tabular_train.csv',
                       help='CSV file with tabular features')
    parser.add_argument('--output-dir', type=str, default='models',
                       help='Output directory for trained models')
    parser.add_argument('--epochs-vision', type=int, default=20,
                       help='Number of epochs for vision model')
    parser.add_argument('--epochs-tabular', type=int, default=50,
                       help='Number of epochs for tabular model')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for training')
    
    args = parser.parse_args()
    
    # Check GPU availability
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ GPU available: {len(gpus)} device(s)")
        print(f"  {gpus}")
    else:
        print("⚠ No GPU detected, using CPU (training will be slower)")
    
    # Train models
    if args.stage in ['vision', 'both']:
        train_vision_model(
            images_dir=args.images_dir,
            labels_csv=args.vision_labels,
            output_dir=os.path.join(args.output_dir, 'vision'),
            epochs=args.epochs_vision,
            batch_size=args.batch_size
        )
    
    if args.stage in ['tabular', 'both']:
        train_tabular_model(
            csv_path=args.tabular_csv,
            output_dir=os.path.join(args.output_dir, 'tabular'),
            epochs=args.epochs_tabular,
            batch_size=args.batch_size
        )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)


if __name__ == '__main__':
    main()
