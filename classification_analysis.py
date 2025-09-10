# classification_analysis.py
from typing import Dict, Any, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
from pdf_saver import save_pdf

# Original class labels for cut
CLASS_LABELS = ["Ideal", "Premium", "Very Good", "Good", "Fair"]


def evaluate_model(model, X_test, y_test) -> Dict[str, Any]:
    """Evaluate a trained classifier and return metrics + confusion matrix."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
        "classification_report": classification_report(
            y_test, y_pred, zero_division=0, target_names=CLASS_LABELS
        )
    }


def analyze_results(models: Dict[str, Any], X_test, y_test) -> Tuple[str, Any, Dict[str, Dict[str, Any]]]:
    """Analyze trained models, save summary figure, and return best model."""
    results = {}

    # Evaluate all models
    for name, clf in models.items():
        res = evaluate_model(clf, X_test, y_test)
        results[name] = res

    # Find best model based on F1 score
    best_model_name = max(results.keys(), key=lambda x: results[x]['f1'])
    best_model = models[best_model_name]
    best_results = results[best_model_name]

    # Create summary figure with all models comparison + best model confusion matrix
    fig = plt.figure(figsize=(16, 10))

    # Left side: Model comparison table
    ax1 = plt.subplot(1, 2, 1)
    ax1.axis('off')

    # Create comparison data
    comparison_data = []
    for name, res in results.items():
        comparison_data.append([
            name,
            f"{res['accuracy']:.3f}",
            f"{res['precision']:.3f}",
            f"{res['recall']:.3f}",
            f"{res['f1']:.3f}"
        ])

    # Sort by F1 score (descending)
    comparison_data.sort(key=lambda x: float(x[4]), reverse=True)

    # Create table
    table_data = [["Model", "Accuracy", "Precision", "Recall", "F1-Score"]] + comparison_data

    # Display table
    table = ax1.table(cellText=table_data[1:],
                      colLabels=table_data[0],
                      cellLoc='center',
                      loc='center',
                      colWidths=[0.3, 0.15, 0.15, 0.15, 0.15])

    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 2)

    # Highlight best model row
    for i in range(len(table_data[0])):
        table[(1, i)].set_facecolor('lightblue')

    ax1.set_title(f"Model Performance Comparison\n(Best: {best_model_name})",
                  fontsize=14, fontweight='bold', pad=20)

    # Right side: Best model confusion matrix
    ax2 = plt.subplot(1, 2, 2)
    sns.heatmap(
        best_results["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        ax=ax2
    )
    ax2.set_title(f"Confusion Matrix - {best_model_name}\nF1: {best_results['f1']:.3f}",
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("True")

    plt.tight_layout()
    save_pdf("fig3")
    plt.close()

    # Print best model summary
    print(f"\n{'=' * 50}")
    print(f"BEST MODEL: {best_model_name}")
    print(f"{'=' * 50}")
    print(f"Accuracy: {best_results['accuracy']:.3f}")
    print(f"Precision: {best_results['precision']:.3f}")
    print(f"Recall: {best_results['recall']:.3f}")
    print(f"F1-Score: {best_results['f1']:.3f}")
    print(f"{'=' * 50}")

    return best_model_name, best_model, results