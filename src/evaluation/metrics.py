"""
Clinical Evaluation Metrics for Embryo Viability Models

Implements medical AI-specific metrics:
- AUC-ROC, Sensitivity, Specificity
- Calibration metrics (Brier score, ECE)
- Clinical utility metrics
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, auc,
    confusion_matrix, classification_report,
    roc_curve, brier_score_loss
)
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClinicalMetrics:
    """Comprehensive clinical evaluation metrics."""
    
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        
    def compute_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        y_pred: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Compute comprehensive metric set."""
        
        if y_pred is None:
            y_pred = (y_pred_proba >= self.threshold).astype(int)
            
        metrics = {}
        
        # Binary classification metrics
        metrics.update(self._compute_classification_metrics(y_true, y_pred, y_pred_proba))
        
        # Calibration metrics
        metrics.update(self._compute_calibration_metrics(y_true, y_pred_proba))
        
        # Clinical metrics
        metrics.update(self._compute_clinical_metrics(y_true, y_pred))
        
        return metrics
        
    def _compute_classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray
    ) -> Dict[str, float]:
        """Standard classification metrics."""
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        return {
            # Primary metrics
            'auc_roc': roc_auc_score(y_true, y_pred_proba),
            'accuracy': (tp + tn) / (tp + tn + fp + fn),
            
            # Clinical metrics (critical for IVF)
            'sensitivity': tp / (tp + fn),  # Recall - detect viable embryos
            'specificity': tn / (tn + fp),  # Avoid non-viable embryos
            'precision': tp / (tp + fp) if (tp + fp) > 0 else 0.0,  # PPV
            'npv': tn / (tn + fn) if (tn + fn) > 0 else 0.0,  # NPV
            
            # Composite metrics
            'f1_score': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0,
            'youdens_index': (tp / (tp + fn)) + (tn / (tn + fp)) - 1,
            
            # Confusion matrix elements
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn)
        }
        
    def _compute_calibration_metrics(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray
    ) -> Dict[str, float]:
        """Calibration and reliability metrics."""
        
        return {
            'brier_score': brier_score_loss(y_true, y_pred_proba),
            'ece': self._expected_calibration_error(y_true, y_pred_proba),
            'mce': self._max_calibration_error(y_true, y_pred_proba)
        }
        
    def _compute_clinical_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Clinical utility metrics."""
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # Number needed to treat/diagnose
        nnt = 1 / (tp / (tp + fn) - fp / (fp + tn)) if (tp / (tp + fn) - fp / (fp + tn)) != 0 else np.inf
        
        # Diagnostic odds ratio
        dor = (tp * tn) / (fp * fn) if (fp * fn) > 0 else np.inf
        
        return {
            'nnt': float(nnt),
            'diagnostic_odds_ratio': float(dor),
            'positive_likelihood_ratio': (tp / (tp + fn)) / (fp / (fp + tn)) if (fp / (fp + tn)) > 0 else np.inf,
            'negative_likelihood_ratio': (fn / (tp + fn)) / (tn / (fp + tn)) if (tn / (fp + tn)) > 0 else 0.0
        }
        
    def _expected_calibration_error(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        n_bins: int = 10
    ) -> float:
        """Expected Calibration Error."""
        
        bins = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(y_pred_proba, bins) - 1
        
        ece = 0.0
        for i in range(n_bins):
            mask = bin_indices == i
            if mask.sum() > 0:
                bin_accuracy = y_true[mask].mean()
                bin_confidence = y_pred_proba[mask].mean()
                ece += mask.sum() / len(y_true) * abs(bin_accuracy - bin_confidence)
                
        return float(ece)
        
    def _max_calibration_error(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        n_bins: int = 10
    ) -> float:
        """Maximum Calibration Error."""
        
        bins = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(y_pred_proba, bins) - 1
        
        mce = 0.0
        for i in range(n_bins):
            mask = bin_indices == i
            if mask.sum() > 0:
                bin_accuracy = y_true[mask].mean()
                bin_confidence = y_pred_proba[mask].mean()
                mce = max(mce, abs(bin_accuracy - bin_confidence))
                
        return float(mce)
        
    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        save_path: Optional[str] = None
    ):
        """Plot ROC curve."""
        
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")
        else:
            plt.show()
            
        plt.close()
        
    def plot_calibration_curve(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        n_bins: int = 10,
        save_path: Optional[str] = None
    ):
        """Plot calibration curve."""
        
        bins = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_indices = np.digitize(y_pred_proba, bins) - 1
        
        bin_accuracies = []
        bin_confidences = []
        bin_counts = []
        
        for i in range(n_bins):
            mask = bin_indices == i
            if mask.sum() > 0:
                bin_accuracies.append(y_true[mask].mean())
                bin_confidences.append(y_pred_proba[mask].mean())
                bin_counts.append(mask.sum())
            else:
                bin_accuracies.append(np.nan)
                bin_confidences.append(bin_centers[i])
                bin_counts.append(0)
                
        plt.figure(figsize=(8, 6))
        plt.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
        plt.plot(bin_confidences, bin_accuracies, 's-', label='Model calibration')
        
        # Add bin sizes as bar chart
        ax2 = plt.gca().twinx()
        ax2.bar(bin_centers, bin_counts, alpha=0.3, width=0.08, color='gray')
        ax2.set_ylabel('Count', color='gray')
        
        plt.xlabel('Predicted Probability')
        plt.ylabel('Actual Frequency')
        plt.title('Calibration Curve')
        plt.legend(loc='upper left')
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Calibration curve saved to {save_path}")
        else:
            plt.show()
            
        plt.close()


def print_metrics_report(metrics: Dict[str, float]):
    """Print formatted metrics report."""
    
    print("\n" + "="*60)
    print("CLINICAL EVALUATION METRICS")
    print("="*60)
    
    print("\n--- Primary Metrics ---")
    print(f"AUC-ROC:        {metrics['auc_roc']:.4f}")
    print(f"Accuracy:       {metrics['accuracy']:.4f}")
    
    print("\n--- Clinical Metrics (Critical for IVF) ---")
    print(f"Sensitivity:    {metrics['sensitivity']:.4f}  (Detect viable embryos)")
    print(f"Specificity:    {metrics['specificity']:.4f}  (Avoid non-viable)")
    print(f"Precision (PPV): {metrics['precision']:.4f}  (Positive predictive value)")
    print(f"NPV:            {metrics['npv']:.4f}  (Negative predictive value)")
    
    print("\n--- Composite Metrics ---")
    print(f"F1 Score:       {metrics['f1_score']:.4f}")
    print(f"Youden's Index: {metrics['youdens_index']:.4f}")
    
    print("\n--- Calibration ---")
    print(f"Brier Score:    {metrics['brier_score']:.4f}  (Lower is better)")
    print(f"ECE:            {metrics['ece']:.4f}  (Lower is better)")
    
    print("\n--- Confusion Matrix ---")
    print(f"True Positives:  {metrics['true_positives']}")
    print(f"True Negatives:  {metrics['true_negatives']}")
    print(f"False Positives: {metrics['false_positives']}")
    print(f"False Negatives: {metrics['false_negatives']}")
    
    print("="*60 + "\n")


def main():
    """Example usage."""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--output-dir", default="evaluation_results")
    
    args = parser.parse_args()
    
    # Load predictions
    df = pd.read_csv(args.predictions_csv)
    
    y_true = df['true_label'].values
    y_pred_proba = df['predicted_probability'].values
    
    # Compute metrics
    evaluator = ClinicalMetrics(threshold=0.5)
    metrics = evaluator.compute_all_metrics(y_true, y_pred_proba)
    
    # Print report
    print_metrics_report(metrics)
    
    # Generate plots
    from pathlib import Path
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    evaluator.plot_roc_curve(
        y_true, y_pred_proba,
        save_path=str(output_dir / "roc_curve.png")
    )
    
    evaluator.plot_calibration_curve(
        y_true, y_pred_proba,
        save_path=str(output_dir / "calibration_curve.png")
    )
    
    # Save metrics to JSON
    import json
    with open(output_dir / "metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)
        
    logger.info(f"Evaluation complete. Results saved to {output_dir}")


if __name__ == "__main__":
    main()
