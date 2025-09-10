# overfitting_handling.py
from typing import Any, Dict, Tuple
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import learning_curve, validation_curve
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from pdf_saver import save_pdf


def get_learning_curve_data(model: Any, X, y, cv: int = 3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Get learning curve data for a model."""
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, scoring="accuracy",
        train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1
    )

    train_mean = np.mean(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)

    return train_sizes, train_mean, val_mean


def evaluate_regularization_techniques(X_train, y_train, X_test, y_test) -> Dict[str, Dict[str, Any]]:
    """Evaluate different regularization techniques and their effectiveness."""

    results = {}

    # === Decision Tree Regularization ===
    deep_tree = DecisionTreeClassifier(max_depth=None, random_state=42)  # prone to overfit
    shallow_tree = DecisionTreeClassifier(max_depth=5, random_state=42)  # regularized

    # Fit and evaluate
    deep_tree.fit(X_train, y_train)
    shallow_tree.fit(X_train, y_train)

    deep_train_acc = accuracy_score(y_train, deep_tree.predict(X_train))
    deep_test_acc = accuracy_score(y_test, deep_tree.predict(X_test))
    shallow_train_acc = accuracy_score(y_train, shallow_tree.predict(X_train))
    shallow_test_acc = accuracy_score(y_test, shallow_tree.predict(X_test))

    results["DecisionTree"] = {
        "Deep": {
            "model": deep_tree,
            "train_acc": deep_train_acc,
            "test_acc": deep_test_acc,
            "overfitting": deep_train_acc - deep_test_acc
        },
        "Shallow": {
            "model": shallow_tree,
            "train_acc": shallow_train_acc,
            "test_acc": shallow_test_acc,
            "overfitting": shallow_train_acc - shallow_test_acc
        }
    }

    # === MLP Regularization ===
    mlp_no_es = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                              early_stopping=False, random_state=42)
    mlp_with_es = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                                early_stopping=True, validation_fraction=0.2,
                                random_state=42)

    # Fit and evaluate
    mlp_no_es.fit(X_train, y_train)
    mlp_with_es.fit(X_train, y_train)

    mlp_no_es_train_acc = accuracy_score(y_train, mlp_no_es.predict(X_train))
    mlp_no_es_test_acc = accuracy_score(y_test, mlp_no_es.predict(X_test))
    mlp_with_es_train_acc = accuracy_score(y_train, mlp_with_es.predict(X_train))
    mlp_with_es_test_acc = accuracy_score(y_test, mlp_with_es.predict(X_test))

    results["MLP"] = {
        "No Early Stopping": {
            "model": mlp_no_es,
            "train_acc": mlp_no_es_train_acc,
            "test_acc": mlp_no_es_test_acc,
            "overfitting": mlp_no_es_train_acc - mlp_no_es_test_acc
        },
        "With Early Stopping": {
            "model": mlp_with_es,
            "train_acc": mlp_with_es_train_acc,
            "test_acc": mlp_with_es_test_acc,
            "overfitting": mlp_with_es_train_acc - mlp_with_es_test_acc
        }
    }

    return results


def demonstrate_overfitting(X_train, y_train, X_test, y_test) -> Tuple[str, Dict[str, Any]]:
    """
    Demonstrate overfitting and regularization techniques.
    Returns best regularization approach and comprehensive analysis.
    """

    # Evaluate all regularization techniques
    results = evaluate_regularization_techniques(X_train, y_train, X_test, y_test)

    # Create comprehensive overfitting analysis figure (2x2 grid)
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('Overfitting Analysis & Regularization Techniques', fontsize=16, fontweight='bold')

    # 1. Decision Tree Learning Curves (Top Left)
    ax1 = plt.subplot(2, 2, 1)

    # Get learning curves for both trees
    try:
        deep_sizes, deep_train, deep_val = get_learning_curve_data(
            results["DecisionTree"]["Deep"]["model"], X_train, y_train)
        shallow_sizes, shallow_train, shallow_val = get_learning_curve_data(
            results["DecisionTree"]["Shallow"]["model"], X_train, y_train)

        ax1.plot(deep_sizes, deep_train, 'o-', label='Deep Tree (Train)', color='red', alpha=0.7)
        ax1.plot(deep_sizes, deep_val, 'o-', label='Deep Tree (Val)', color='red', linestyle='--')
        ax1.plot(shallow_sizes, shallow_train, 'o-', label='Shallow Tree (Train)', color='blue', alpha=0.7)
        ax1.plot(shallow_sizes, shallow_val, 'o-', label='Shallow Tree (Val)', color='blue', linestyle='--')

        ax1.set_xlabel('Training Set Size')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Decision Tree Learning Curves')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

    except Exception as e:
        ax1.text(0.5, 0.5, f'Learning curve error:\n{str(e)[:50]}...',
                 ha='center', va='center', transform=ax1.transAxes)

    # 2. MLP Learning Curves (Top Right)
    ax2 = plt.subplot(2, 2, 2)

    try:
        mlp_no_sizes, mlp_no_train, mlp_no_val = get_learning_curve_data(
            results["MLP"]["No Early Stopping"]["model"], X_train, y_train)
        mlp_es_sizes, mlp_es_train, mlp_es_val = get_learning_curve_data(
            results["MLP"]["With Early Stopping"]["model"], X_train, y_train)

        ax2.plot(mlp_no_sizes, mlp_no_train, 'o-', label='No Early Stop (Train)', color='red', alpha=0.7)
        ax2.plot(mlp_no_sizes, mlp_no_val, 'o-', label='No Early Stop (Val)', color='red', linestyle='--')
        ax2.plot(mlp_es_sizes, mlp_es_train, 'o-', label='With Early Stop (Train)', color='blue', alpha=0.7)
        ax2.plot(mlp_es_sizes, mlp_es_val, 'o-', label='With Early Stop (Val)', color='blue', linestyle='--')

        ax2.set_xlabel('Training Set Size')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('MLP Learning Curves')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    except Exception as e:
        ax2.text(0.5, 0.5, f'Learning curve error:\n{str(e)[:50]}...',
                 ha='center', va='center', transform=ax2.transAxes)

    # 3. Overfitting Comparison (Bottom Left)
    ax3 = plt.subplot(2, 2, 3)

    # Extract overfitting scores
    techniques = ['Deep Tree', 'Shallow Tree', 'MLP No ES', 'MLP With ES']
    overfitting_scores = [
        results["DecisionTree"]["Deep"]["overfitting"],
        results["DecisionTree"]["Shallow"]["overfitting"],
        results["MLP"]["No Early Stopping"]["overfitting"],
        results["MLP"]["With Early Stopping"]["overfitting"]
    ]

    colors = ['red' if score > 0.05 else 'orange' if score > 0.02 else 'green' for score in overfitting_scores]
    bars = ax3.bar(techniques, overfitting_scores, color=colors, alpha=0.7, edgecolor='black')

    ax3.set_ylabel('Overfitting Score (Train - Test)')
    ax3.set_title('Overfitting Comparison')
    ax3.tick_params(axis='x', rotation=45)
    ax3.axhline(y=0.02, color='orange', linestyle='--', alpha=0.7, label='Acceptable (0.02)')
    ax3.axhline(y=0.05, color='red', linestyle='--', alpha=0.7, label='High (0.05)')
    ax3.legend()

    # Add value labels
    for bar, score in zip(bars, overfitting_scores):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                 f'{score:.3f}', ha='center', va='bottom', fontsize=9)

    # 4. Test Accuracy Comparison (Bottom Right)
    ax4 = plt.subplot(2, 2, 4)

    test_accuracies = [
        results["DecisionTree"]["Deep"]["test_acc"],
        results["DecisionTree"]["Shallow"]["test_acc"],
        results["MLP"]["No Early Stopping"]["test_acc"],
        results["MLP"]["With Early Stopping"]["test_acc"]
    ]

    bars = ax4.bar(techniques, test_accuracies, color='skyblue', alpha=0.7, edgecolor='navy')
    ax4.set_ylabel('Test Accuracy')
    ax4.set_title('Test Performance Comparison')
    ax4.tick_params(axis='x', rotation=45)
    ax4.set_ylim(0, 1)

    # Add value labels
    for bar, acc in zip(bars, test_accuracies):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{acc:.3f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    save_pdf("fig5")
    plt.close()

    # Find best regularization technique (lowest overfitting + highest test accuracy)
    technique_scores = []
    technique_names = techniques

    for i, (technique, overfit, test_acc) in enumerate(zip(techniques, overfitting_scores, test_accuracies)):
        # Score = test_accuracy - overfitting_penalty
        score = test_acc - (overfit * 2)  # penalize overfitting
        technique_scores.append((technique, score, overfit, test_acc))

    # Sort by score (descending)
    technique_scores.sort(key=lambda x: x[1], reverse=True)
    best_technique = technique_scores[0]

    print(f"\n{'=' * 60}")
    print(f"OVERFITTING ANALYSIS SUMMARY")
    print(f"{'=' * 60}")
    print(f"Best Regularization: {best_technique[0]}")
    print(f"Test Accuracy: {best_technique[3]:.3f}")
    print(f"Overfitting Score: {best_technique[2]:.3f}")
    print(f"Combined Score: {best_technique[1]:.3f}")
    print(f"{'=' * 60}")

    # Print all results
    print("\nAll Techniques Performance:")
    for technique, score, overfit, test_acc in technique_scores:
        status = "✓ Good" if overfit < 0.02 else "⚠ Moderate" if overfit < 0.05 else "✗ High Overfitting"
        print(f"  {technique}: Test={test_acc:.3f}, Overfitting={overfit:.3f} ({status})")

    return best_technique[0], {
        'best_technique': best_technique[0],
        'all_results': results,
        'technique_scores': technique_scores,
        'recommendations': {
            'decision_tree': 'Use shallow tree (max_depth=5) to prevent overfitting',
            'mlp': 'Use early stopping for better generalization',
            'general': 'Monitor train-test gap; >0.05 indicates significant overfitting'
        }
    }