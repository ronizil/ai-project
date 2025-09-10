# performance_analysis.py

import time
from typing import Dict, Any, Tuple
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import learning_curve
import pandas as pd
from pdf_saver import save_pdf


def measure_training_times(models: Dict[str, Any], X_train, y_train) -> Dict[str, float]:
    """Measure training time for each model."""
    times = {}
    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        end = time.time()
        times[name] = end - start
    return times


def get_feature_importance(models: Dict[str, Any], feature_names: list) -> Dict[str, np.ndarray]:
    """Get feature importance for models that support it."""
    importance_data = {}
    for name, model in models.items():
        if hasattr(model, "feature_importances_"):
            importance_data[name] = model.feature_importances_
    return importance_data


def calculate_multiclass_auc(models: Dict[str, Any], X_test, y_test, class_labels: list) -> Dict[str, float]:
    """Calculate AUC scores for multiclass models."""
    y_bin = label_binarize(y_test, classes=list(range(len(class_labels))))
    n_classes = y_bin.shape[1]
    auc_scores = {}

    for name, model in models.items():
        if not hasattr(model, "predict_proba"):
            continue
        y_score = model.predict_proba(X_test)

        auc_total = []
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
            roc_auc = auc(fpr, tpr)
            auc_total.append(roc_auc)

        auc_scores[name] = np.mean(auc_total)

    return auc_scores


def get_learning_curve_data(model, X, y) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Get learning curve data for a model."""
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=3, scoring="accuracy",
        train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1
    )

    train_mean = np.mean(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)

    return train_sizes, train_mean, val_mean


def run_performance_analysis(models: Dict[str, Any],
                             X_train, y_train,
                             X_test, y_test,
                             feature_names: list,
                             results: Dict[str, Dict[str, float]],
                             class_labels: list) -> Tuple[str, Dict[str, Any]]:
    """
    Run comprehensive performance analysis and save single summary figure.
    Returns best model name and complete analysis results.
    """

    # Collect all performance data
    training_times = measure_training_times(models, X_train, y_train)
    feature_importance = get_feature_importance(models, feature_names)
    auc_scores = calculate_multiclass_auc(models, X_test, y_test, class_labels)

    # Find best model based on F1 score from results
    best_model_name = max(results.keys(), key=lambda x: results[x]['f1'])
    best_model = models[best_model_name]

    # Create comprehensive summary figure (2x3 grid)
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(f'Performance Analysis Summary (Best Model: {best_model_name})', fontsize=16, fontweight='bold')

    # 1. Model Performance Comparison (Top Left)
    ax1 = plt.subplot(2, 3, 1)
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    model_names = list(results.keys())

    x = np.arange(len(model_names))
    width = 0.2

    for i, metric in enumerate(metrics):
        values = [results[model][metric] for model in model_names]
        ax1.bar(x + i * width, values, width, label=metric.capitalize(), alpha=0.8)

    ax1.set_xlabel('Models')
    ax1.set_ylabel('Score')
    ax1.set_title('Model Performance Metrics')
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels(model_names, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Training Time Comparison (Top Middle)
    ax2 = plt.subplot(2, 3, 2)
    times = list(training_times.values())
    names = list(training_times.keys())
    bars = ax2.bar(names, times, color='lightblue', edgecolor='navy', alpha=0.7)
    ax2.set_ylabel('Training Time (seconds)')
    ax2.set_title('Training Time Comparison')
    ax2.tick_params(axis='x', rotation=45)

    # Add value labels on bars
    for bar, time_val in zip(bars, times):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{time_val:.2f}s', ha='center', va='bottom')

    # 3. AUC Scores (Top Right)
    ax3 = plt.subplot(2, 3, 3)
    if auc_scores:
        auc_names = list(auc_scores.keys())
        auc_values = list(auc_scores.values())
        bars = ax3.bar(auc_names, auc_values, color='orange', edgecolor='darkorange', alpha=0.7)
        ax3.set_ylabel('Average AUC Score')
        ax3.set_title('Multiclass AUC Comparison')
        ax3.tick_params(axis='x', rotation=45)
        ax3.set_ylim(0, 1)

        # Add value labels
        for bar, auc_val in zip(bars, auc_values):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{auc_val:.3f}', ha='center', va='bottom')
    else:
        ax3.text(0.5, 0.5, 'No AUC data\n(Models lack predict_proba)',
                 ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('AUC Scores')

    # 4. Feature Importance for Best Model (Bottom Left)
    ax4 = plt.subplot(2, 3, 4)
    if best_model_name in feature_importance:
        importance = feature_importance[best_model_name]
        # Show top 10 features
        sorted_idx = np.argsort(importance)[::-1][:10]
        sorted_features = [feature_names[i] for i in sorted_idx]
        sorted_importance = importance[sorted_idx]

        bars = ax4.barh(sorted_features, sorted_importance, color='lightgreen', edgecolor='darkgreen', alpha=0.7)
        ax4.set_xlabel('Importance')
        ax4.set_title(f'Top 10 Features - {best_model_name}')
        ax4.invert_yaxis()
    else:
        ax4.text(0.5, 0.5, f'{best_model_name}\ndoes not support\nfeature importance',
                 ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Feature Importance')

    # 5. Learning Curve for Best Model (Bottom Middle)
    ax5 = plt.subplot(2, 3, 5)
    try:
        train_sizes, train_mean, val_mean = get_learning_curve_data(best_model, X_train, y_train)
        ax5.plot(train_sizes, train_mean, 'o-', label='Training', linewidth=2, markersize=6)
        ax5.plot(train_sizes, val_mean, 'o-', label='Validation', linewidth=2, markersize=6)
        ax5.set_xlabel('Training Set Size')
        ax5.set_ylabel('Accuracy')
        ax5.set_title(f'Learning Curve - {best_model_name}')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    except Exception as e:
        ax5.text(0.5, 0.5, f'Learning curve\nerror:\n{str(e)[:50]}...',
                 ha='center', va='center', transform=ax5.transAxes)
        ax5.set_title('Learning Curve')

    # 6. Best Model Summary (Bottom Right)
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')

    best_results = results[best_model_name]
    summary_text = f"""BEST MODEL SUMMARY

Model: {best_model_name}

Performance Metrics:
• Accuracy: {best_results['accuracy']:.3f}
• Precision: {best_results['precision']:.3f}
• Recall: {best_results['recall']:.3f}
• F1-Score: {best_results['f1']:.3f}

Training Time: {training_times.get(best_model_name, 'N/A')} seconds

{f"Average AUC: {auc_scores.get(best_model_name, 'N/A'):.3f}" if best_model_name in auc_scores else ""}

Recommended for further analysis
and deployment."""

    ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes, fontsize=11,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

    plt.tight_layout()
    save_pdf("fig4")
    plt.close()

    # Print comprehensive summary
    print(f"\n{'=' * 60}")
    print(f"COMPREHENSIVE PERFORMANCE ANALYSIS")
    print(f"{'=' * 60}")
    print(f"Best Model: {best_model_name}")
    print(f"F1-Score: {best_results['f1']:.3f}")
    print(f"Training Time: {training_times.get(best_model_name, 'N/A')} seconds")
    if best_model_name in auc_scores:
        print(f"Average AUC: {auc_scores[best_model_name]:.3f}")
    print(f"{'=' * 60}")

    # Return analysis results
    analysis_summary = {
        'best_model_name': best_model_name,
        'best_model': best_model,
        'training_times': training_times,
        'feature_importance': feature_importance,
        'auc_scores': auc_scores,
        'performance_metrics': results
    }

    return best_model_name, analysis_summary