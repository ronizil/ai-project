# risk_function.py
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, log_loss
import matplotlib.pyplot as plt
from pdf_saver import save_pdf


def calculate_custom_risk_function(y_true: np.ndarray, y_pred: np.ndarray,
                                   y_proba: np.ndarray = None,
                                   cost_matrix: np.ndarray = None) -> Dict[str, float]:
    """
    Calculate custom risk function for diamond cut classification.

    Risk function combines multiple loss components:
    1. Classification error (0-1 loss)
    2. Weighted misclassification costs
    3. Confidence penalty (entropy-based)

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Prediction probabilities (optional)
        cost_matrix: Custom cost matrix for misclassifications (optional)

    Returns:
        Dictionary with risk components and total risk
    """

    # Default cost matrix for diamond cut classification
    # Higher cost for misclassifying premium cuts as lower quality
    if cost_matrix is None:
        # Rows = true, Cols = predicted
        # [Ideal, Premium, Very Good, Good, Fair]
        cost_matrix = np.array([
            [0.0, 1.0, 2.0, 4.0, 8.0],  # True Ideal misclassified
            [2.0, 0.0, 1.0, 3.0, 6.0],  # True Premium misclassified
            [3.0, 2.0, 0.0, 1.0, 4.0],  # True Very Good misclassified
            [4.0, 3.0, 2.0, 0.0, 2.0],  # True Good misclassified
            [5.0, 4.0, 3.0, 2.0, 0.0]  # True Fair misclassified
        ])

    # 1. Classification Error (0-1 Loss)
    classification_error = 1 - accuracy_score(y_true, y_pred)

    # 2. Weighted Misclassification Cost
    weighted_cost = 0.0
    for i, (true_label, pred_label) in enumerate(zip(y_true, y_pred)):
        weighted_cost += cost_matrix[true_label, pred_label]
    weighted_cost = weighted_cost / len(y_true)  # Average cost per sample

    # 3. Confidence Penalty (if probabilities available)
    confidence_penalty = 0.0
    if y_proba is not None:
        # Penalize low-confidence predictions using entropy
        epsilon = 1e-15  # Avoid log(0)
        y_proba_clipped = np.clip(y_proba, epsilon, 1 - epsilon)
        entropy = -np.sum(y_proba_clipped * np.log(y_proba_clipped), axis=1)
        confidence_penalty = np.mean(entropy)

    # 4. Total Risk Function
    # Weighted combination of components
    total_risk = (0.4 * classification_error +
                  0.5 * (weighted_cost / 10.0) +  # Normalize cost
                  0.1 * (confidence_penalty / 2.0))  # Normalize entropy

    return {
        'classification_error': classification_error,
        'weighted_cost': weighted_cost,
        'confidence_penalty': confidence_penalty,
        'total_risk': total_risk,
        'accuracy': 1 - classification_error
    }


def evaluate_all_models_risk(models: Dict[str, Any], X_test: np.ndarray,
                             y_test: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Evaluate risk function for all models and create comparison."""

    risk_results = {}

    for model_name, model in models.items():
        # Get predictions
        y_pred = model.predict(X_test)

        # Get probabilities if available
        y_proba = None
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)

        # Calculate risk
        risk_metrics = calculate_custom_risk_function(y_test, y_pred, y_proba)

        # Add standard metrics for comparison
        risk_metrics.update({
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0)
        })

        risk_results[model_name] = risk_metrics

    return risk_results


def create_risk_analysis_summary(risk_results: Dict[str, Dict[str, float]]) -> str:
    """Create comprehensive risk analysis summary and save figure."""

    # Find best model based on lowest total risk
    best_model = min(risk_results.keys(), key=lambda x: risk_results[x]['total_risk'])

    # Create risk comparison figure with more space
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 14))
    fig.suptitle('Risk Function Analysis Summary', fontsize=18, fontweight='bold', y=0.96)

    models = list(risk_results.keys())

    # 1. Total Risk Comparison
    total_risks = [risk_results[m]['total_risk'] for m in models]
    bars1 = ax1.bar(models, total_risks, color='lightcoral', alpha=0.7, edgecolor='darkred')
    ax1.set_title('Total Risk Comparison (Lower is Better)', fontsize=14, pad=15)
    ax1.set_ylabel('Total Risk Score', fontsize=12)

    # Rotate x-axis labels and adjust positioning
    ax1.set_xticklabels(models, rotation=25, ha='right', fontsize=10)

    # Add more space at the top for value labels
    max_risk = max(total_risks)
    ax1.set_ylim(0, max_risk * 1.15)

    # Highlight best model
    best_idx = models.index(best_model)
    bars1[best_idx].set_color('lightgreen')

    # Add value labels with better positioning
    for bar, risk in zip(bars1, total_risks):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max_risk * 0.02,
                 f'{risk:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 2. Risk Components Breakdown
    components = ['classification_error', 'weighted_cost', 'confidence_penalty']
    component_labels = ['Classification Error', 'Weighted Cost', 'Confidence Penalty']
    x = np.arange(len(models))
    width = 0.25

    colors = ['steelblue', 'orange', 'lightgreen']

    for i, (component, label) in enumerate(zip(components, component_labels)):
        values = [risk_results[m][component] for m in models]
        ax2.bar(x + i * width, values, width, label=label, alpha=0.8, color=colors[i])

    ax2.set_title('Risk Components Breakdown', fontsize=14, pad=15)
    ax2.set_ylabel('Component Score', fontsize=12)
    ax2.set_xlabel('Models', fontsize=12)
    ax2.set_xticks(x + width)
    ax2.set_xticklabels(models, rotation=25, ha='right', fontsize=10)
    ax2.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10)

    # Set y-axis limits with more padding to prevent values from going out of frame
    all_values = []
    for component in components:
        all_values.extend([risk_results[m][component] for m in models])
    max_val = max(all_values)
    ax2.set_ylim(0, max_val * 1.2)

    # 3. Traditional Metrics vs Risk
    risks = [risk_results[m]['total_risk'] for m in models]
    f1_scores = [risk_results[m]['f1'] for m in models]

    ax3.scatter(risks, f1_scores, s=120, alpha=0.7,
                c=['lightgreen' if m == best_model else 'steelblue' for m in models])

    # Better annotation positioning with offset and padding
    for i, model in enumerate(models):
        # Calculate offset to avoid overlapping
        offset_x = 5 if i % 2 == 0 else -5
        offset_y = 5 if i < len(models) // 2 else -10
        ha = 'left' if i % 2 == 0 else 'right'
        va = 'bottom' if i < len(models) // 2 else 'top'

        ax3.annotate(model, (risks[i], f1_scores[i]),
                     xytext=(offset_x, offset_y),
                     textcoords='offset points',
                     fontsize=10, ha=ha, va=va,
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    ax3.set_xlabel('Total Risk (Lower Better)', fontsize=12)
    ax3.set_ylabel('F1 Score (Higher Better)', fontsize=12)
    ax3.set_title('Risk vs Performance Trade-off', fontsize=14, pad=15)
    ax3.grid(True, alpha=0.3)

    # Add more padding to axis limits to prevent annotations from going out of frame
    risk_range = max(risks) - min(risks)
    f1_range = max(f1_scores) - min(f1_scores)
    ax3.set_xlim(min(risks) - risk_range * 0.15, max(risks) + risk_range * 0.25)
    ax3.set_ylim(min(f1_scores) - f1_range * 0.1, max(f1_scores) + f1_range * 0.15)

    # 4. Model Ranking Table
    ax4.axis('off')

    # Sort models by total risk
    sorted_models = sorted(risk_results.items(), key=lambda x: x[1]['total_risk'])

    table_data = [['Rank', 'Model', 'Total Risk', 'Accuracy', 'F1-Score']]
    for rank, (model, metrics) in enumerate(sorted_models, 1):
        table_data.append([
            str(rank),
            model,
            f"{metrics['total_risk']:.3f}",
            f"{metrics['accuracy']:.3f}",
            f"{metrics['f1']:.3f}"
        ])

    table = ax4.table(cellText=table_data[1:], colLabels=table_data[0],
                      cellLoc='center', loc='center',
                      colWidths=[0.12, 0.35, 0.18, 0.18, 0.17])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.2)

    # Style the table
    for i in range(len(table_data)):
        for j in range(len(table_data[0])):
            cell = table[(i, j)]
            if i == 0:  # Header row
                cell.set_facecolor('#4472C4')
                cell.set_text_props(weight='bold', color='white')
            elif i == 1:  # Best model row
                cell.set_facecolor('lightgreen')
                cell.set_text_props(weight='bold')
            else:
                cell.set_facecolor('#F2F2F2')

    ax4.set_title('Model Ranking by Risk Function', fontsize=14, pad=30, fontweight='bold')

    # Adjust layout with more padding and spacing
    plt.subplots_adjust(left=0.08, right=0.92, top=0.92, bottom=0.12, hspace=0.35, wspace=0.4)

    # Save the figure
    try:
        save_pdf("fig6")
        print("✓ PDF saved to → figures_pdf\\fig6.pdf")
    except Exception as e:
        print(f"Error saving fig6: {e}")
        # Fallback save method
        plt.savefig("fig6.pdf", bbox_inches='tight', dpi=300)
        print("✓ PDF saved to → fig6.pdf (fallback)")

    plt.close()

    # Generate text summary
    best_metrics = risk_results[best_model]
    summary = f"""
RISK FUNCTION ANALYSIS SUMMARY
{'=' * 50}

Best Model (Lowest Risk): {best_model}
- Total Risk Score: {best_metrics['total_risk']:.3f}
- Classification Error: {best_metrics['classification_error']:.3f}
- Weighted Cost: {best_metrics['weighted_cost']:.3f}
- Confidence Penalty: {best_metrics['confidence_penalty']:.3f}

Performance Metrics:
- Accuracy: {best_metrics['accuracy']:.3f}
- F1-Score: {best_metrics['f1']:.3f}

Risk Function Components:
1. Classification Error (40% weight): Standard 0-1 loss
2. Weighted Cost (50% weight): Custom cost matrix for cut misclassification
3. Confidence Penalty (10% weight): Entropy-based uncertainty penalty

The custom cost matrix penalizes misclassifying premium cuts (Ideal, Premium) 
as lower quality cuts more heavily than the reverse, reflecting real-world
diamond valuation where cut quality significantly impacts price.
"""

    print(summary)
    return best_model


# Usage function to integrate with main pipeline
def run_risk_analysis(models: Dict[str, Any], X_test: np.ndarray,
                      y_test: np.ndarray) -> str:
    """
    Complete risk function analysis for the project.
    Returns name of best model according to risk function.
    """
    # Remove the duplicate print statements since main.py already handles this
    risk_results = evaluate_all_models_risk(models, X_test, y_test)
    best_risk_model = create_risk_analysis_summary(risk_results)

    return best_risk_model