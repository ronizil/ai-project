# main.py
import pandas as pd
import warnings
from feature_engineering import preprocess_diamonds
from hyperparameter_tuning import tune_hyperparameters
from classification_analysis import analyze_results
from overfitting_handling import demonstrate_overfitting
from performance_analysis import run_performance_analysis
from risk_function import run_risk_analysis

# Suppress irrelevant warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Class labels for cut
CLASS_LABELS = ["Ideal", "Premium", "Very Good", "Good", "Fair"]


def main():
    """
    Complete machine learning pipeline for diamond cut classification.
    Generates 5 comprehensive summary figures:
    - fig1: Feature distributions table
    - fig2: Blue correlation heatmap
    - fig3: Model analysis summary (best model selection)
    - fig4: Performance analysis summary
    - fig5: Overfitting analysis summary
    - fig6: Risk function analysis summary
    """

    input_csv = "Diamonds Prices2022.csv"

    print("=" * 70)
    print("DIAMOND CUT CLASSIFICATION PIPELINE")
    print("=" * 70)

    # === Step 1: Data Preprocessing & EDA ===
    print("\n🔧 STEP 1: Data Preprocessing & EDA")
    print("-" * 50)

    artifacts = preprocess_diamonds(input_csv, target_col="cut")
    df_numeric = artifacts["df_numeric"]
    feature_names = artifacts["feature_names"]

    print(f"✓ Dataset cleaned and preprocessed")
    print(f"✓ Saved fig1: Feature distributions table")
    print(f"✓ Saved fig2: Blue correlation heatmap")

    print(f"\nDataset Info:")
    print(f"  • Total samples: {len(df_numeric)}")
    print(f"  • Features: {len(feature_names)}")
    print(f"  • Target classes: {len(CLASS_LABELS)}")

    print(f"\nDataset Split:")
    print(f"  • Training: {len(artifacts['y_train'])} samples")
    print(f"  • Validation: {len(artifacts['y_val'])} samples")
    print(f"  • Test: {len(artifacts['y_test'])} samples")

    # === Step 2: Prepare labels for classification ===
    print(f"\n📊 STEP 2: Label Preparation")
    print("-" * 50)

    # Shift labels to [0..4] for sklearn compatibility
    y_train = artifacts["y_train"] - 1
    y_val = artifacts["y_val"] - 1
    y_test = artifacts["y_test"] - 1

    print("✓ Labels shifted to range [0-4] for sklearn compatibility")

    # === Step 3: Hyperparameter Tuning ===
    print(f"\n🎯 STEP 3: Hyperparameter Tuning")
    print("-" * 50)

    print("Training optimized models...")
    print("  • Decision Tree (GridSearchCV)")
    print("  • Random Forest (GridSearchCV)")
    print("  • MLP Neural Network (GridSearchCV)")
    print("  • XGBoost (GridSearchCV)")

    models = tune_hyperparameters(artifacts["X_train"], y_train)

    print(f"✓ {len(models)} models trained with optimal hyperparameters")

    # === Step 4: Model Analysis & Best Model Selection ===
    print(f"\n📈 STEP 4: Model Analysis & Selection")
    print("-" * 50)

    best_model_name, best_model, results = analyze_results(models, artifacts["X_test"], y_test)

    print(f"✓ All models evaluated and compared")
    print(f"✓ Saved fig3: Model analysis summary")
    print(f"✓ Best model selected: {best_model_name}")
    print(f"✓ Best F1-Score: {results[best_model_name]['f1']:.3f}")

    # === Step 5: Performance Analysis ===
    print(f"\n⚡ STEP 5: Comprehensive Performance Analysis")
    print("-" * 50)

    best_perf_name, analysis_data = run_performance_analysis(
        models,
        artifacts["X_train"], y_train,
        artifacts["X_test"], y_test,
        feature_names,
        results,
        CLASS_LABELS
    )

    print(f"✓ Performance analysis completed")
    print(f"✓ Saved fig4: Performance analysis summary")
    print(f"✓ Training times, feature importance, AUC scores analyzed")

    # === Step 6: Overfitting Analysis ===
    print(f"\n🛡️  STEP 6: Overfitting Analysis & Regularization")
    print("-" * 50)

    best_regularization, overfitting_data = demonstrate_overfitting(
        artifacts["X_train"], y_train,
        artifacts["X_test"], y_test
    )

    print(f"✓ Overfitting analysis completed")
    print(f"✓ Saved fig4: Overfitting analysis summary")
    print(f"✓ Best regularization technique: {best_regularization}")

    # === Step 7: Risk Function Analysis ===
    print(f"\n🎯 STEP 7: Risk Function Analysis")
    print("-" * 50)

    best_risk_model = run_risk_analysis(
        models,
        artifacts["X_test"],
        y_test
    )

    print(f"✓ Risk function analysis completed")
    print(f"✓ Saved fig6: Risk function analysis summary")
    print(f"✓ Best model by risk function: {best_risk_model}")

    # === Final Summary ===
    print(f"\n" + "=" * 70)
    print("🎉 PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(f"\n📊 FINAL RESULTS SUMMARY:")
    print(f"  • Best Overall Model: {best_model_name}")
    print(f"  • Best Risk-Based Model: {best_risk_model}")
    print(f"  • Test Accuracy: {results[best_model_name]['accuracy']:.3f}")
    print(f"  • Test F1-Score: {results[best_model_name]['f1']:.3f}")
    print(f"  • Best Regularization: {best_regularization}")

    if best_model_name in analysis_data.get('training_times', {}):
        training_time = analysis_data['training_times'][best_model_name]
        print(f"  • Training Time: {training_time:.2f} seconds")

    if best_model_name in analysis_data.get('auc_scores', {}):
        auc_score = analysis_data['auc_scores'][best_model_name]
        print(f"  • Average AUC: {auc_score:.3f}")

    print(f"\n📁 GENERATED FILES:")
    print(f"  • fig1.pdf - Feature distributions table")
    print(f"  • fig2.pdf - Blue correlation heatmap")
    print(f"  • fig3.pdf - Model analysis & selection summary")
    print(f"  • fig4.pdf - Performance analysis summary")
    print(f"  • fig5.pdf - Overfitting analysis summary")
    print(f"  • fig6.pdf - Risk function analysis summary")
    print(f"  • diamonds_clean_numeric.csv - Processed dataset")

    print(f"\n🔬 RECOMMENDATIONS FOR FURTHER ANALYSIS:")
    print(f"  • Use {best_model_name} for production deployment")
    print(f"  • Consider {best_risk_model} for risk-aware applications")
    print(f"  • Apply {best_regularization.lower()} techniques to prevent overfitting")

    if best_model_name in analysis_data.get('feature_importance', {}):
        print(f"  • Focus on top features for model interpretation")

    print(f"  • Consider ensemble methods combining top 2-3 models")

    print(f"\n✅ All analysis complete! Check the generated PDF figures for detailed insights.")

    # Return key results for further use
    return {
        'best_model': best_model,
        'best_model_name': best_model_name,
        'best_risk_model': best_risk_model,
        'all_models': models,
        'results': results,
        'artifacts': artifacts,
        'analysis_data': analysis_data,
        'overfitting_data': overfitting_data
    }


if __name__ == "__main__":
    pipeline_results = main()