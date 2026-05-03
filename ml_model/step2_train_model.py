# step2_train_model.py
# PURPOSE: Train the commute risk classifier correctly.
#
# KEY METHODOLOGICAL DECISIONS (and why):
#
# 1. We use a Pipeline (sklearn.pipeline.Pipeline) to chain preprocessing + model.
#    This is the CORRECT way to prevent data leakage during cross-validation.
#    Each CV fold will fit its own scaler on that fold's training data only.
#
# 2. We use StratifiedKFold cross-validation (5-fold).
#    "Stratified" means each fold has the same class ratio as the full dataset.
#    This gives a reliable estimate of real-world performance.
#
# 3. We test two models: Random Forest and Gradient Boosting.
#    - Random Forest: fast, interpretable, doesn't strictly need scaling
#    - Gradient Boosting: often higher accuracy, still tree-based
#    Both are appropriate for a FYP classification task.
#    We do NOT use scaling inside the RF pipeline (trees don't need it).
#    We DO use scaling inside the GB pipeline (helps with some implementations).
#
# 4. We use train_test_split FIRST, then do CV only on the training split.
#    The test set is touched ONLY once at the very end for final evaluation.
#    This is the gold standard evaluation protocol.
#
# 5. We save the entire pipeline (preprocessing + model) as one .pkl file.
#    This guarantees that at prediction time, the exact same transformations
#    are applied — no manual re-encoding needed.

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend — works on all machines
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection   import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing     import LabelEncoder, StandardScaler
from sklearn.ensemble          import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline          import Pipeline
from sklearn.compose           import ColumnTransformer
from sklearn.preprocessing     import OneHotEncoder
from sklearn.metrics           import (classification_report, confusion_matrix,
                                       accuracy_score, ConfusionMatrixDisplay)

SEED      = 42
DATA_FILE = 'commute_risk_dataset.csv'
MODEL_FILE = 'commute_risk_model.pkl'


# ── Step A: Load and inspect data ─────────────────────────────────────────────
print("=" * 60)
print("STEP A: Loading dataset")
print("=" * 60)

df = pd.read_csv(DATA_FILE)
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\nClass distribution:")
print(df['risk_level'].value_counts())
print(df['risk_level'].value_counts(normalize=True).round(3))


# ── Step B: Define features and target ────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP B: Preparing features and target")
print("=" * 60)

# Features the model will use
NUMERICAL_FEATURES    = ['hour_of_day', 'is_weekend', 'is_rush_hour',
                          'temperature', 'precipitation_rate', 'visibility', 'wind_speed']
CATEGORICAL_FEATURES  = ['weather_code', 'commute_mode']

X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
y = df['risk_level']

print(f"Feature matrix shape: {X.shape}")
print(f"Numerical features : {NUMERICAL_FEATURES}")
print(f"Categorical features: {CATEGORICAL_FEATURES}")
print(f"Target classes: {sorted(y.unique())}")


# ── Step C: Train / Test split ────────────────────────────────────────────────
# CRITICAL: The test set is held out COMPLETELY until final evaluation.
# We never look at it, tune on it, or use it for cross-validation.
print("\n" + "=" * 60)
print("STEP C: Train / Test split (80/20, stratified)")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size    = 0.2,
    random_state = SEED,
    stratify     = y      # Maintains class proportions in both splits
)

print(f"Training set  : {X_train.shape[0]} samples")
print(f"Test set      : {X_test.shape[0]} samples")
print(f"\nTraining class distribution:")
print(y_train.value_counts(normalize=True).round(3))
print(f"\nTest class distribution:")
print(y_test.value_counts(normalize=True).round(3))


# ── Step D: Build preprocessing pipeline ─────────────────────────────────────
# ColumnTransformer applies different transformations to different columns.
# - Numerical: StandardScaler (zero mean, unit variance)
#   Note: trees don't need this, but including it makes the pipeline general
#   and correct for any model (especially Gradient Boosting)
# - Categorical: OneHotEncoder
#   handle_unknown='ignore' means unseen categories at prediction time → all zeros
#   (this handles the edge case where a new weather code comes in)
print("\n" + "=" * 60)
print("STEP D: Building preprocessing + model pipelines")
print("=" * 60)

preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), NUMERICAL_FEATURES),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_FEATURES)
])

# ── Step E: Define models ─────────────────────────────────────────────────────
models = {
    'Random Forest': Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators = 200,    # More trees = more stable predictions
            max_depth    = None,   # Grow full trees (RF handles overfitting via bagging)
            min_samples_split = 5, # Require 5 samples to split (slight regularization)
            min_samples_leaf  = 2, # Each leaf needs at least 2 samples
            class_weight = 'balanced',  # Handles class imbalance automatically
            random_state = SEED,
            n_jobs       = -1      # Use all CPU cores
        ))
    ]),
    'Gradient Boosting': Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', GradientBoostingClassifier(
            n_estimators   = 200,
            learning_rate  = 0.1,
            max_depth      = 4,
            min_samples_split = 5,
            min_samples_leaf  = 2,
            random_state   = SEED
        ))
    ])
}


# ── Step F: Cross-validation on training set only ─────────────────────────────
# StratifiedKFold: 5 folds, each fold maintains class balance.
# The Pipeline ensures preprocessing is re-fit inside each fold — NO data leakage.
print("\n" + "=" * 60)
print("STEP E: Cross-validation on training set (5-fold stratified)")
print("=" * 60)
print("NOTE: This may take 1-2 minutes for Gradient Boosting.")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_results = {}

for name, pipeline in models.items():
    print(f"\n  Training {name}...")
    scores = cross_val_score(pipeline, X_train, y_train,
                             cv=cv, scoring='accuracy', n_jobs=-1)
    cv_results[name] = scores
    print(f"  CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"  Per-fold   : {[round(s,4) for s in scores]}")


# ── Step F: Select best model ─────────────────────────────────────────────────
best_name = max(cv_results, key=lambda k: cv_results[k].mean())
print(f"\n{'=' * 60}")
print(f"STEP F: Best model by CV accuracy: {best_name}")
print(f"{'=' * 60}")


# ── Step G: Fit best model on FULL training set ───────────────────────────────
print(f"\nFitting {best_name} on full training set...")
best_pipeline = models[best_name]
best_pipeline.fit(X_train, y_train)
print("Done.")


# ── Step H: Final evaluation on held-out TEST set ────────────────────────────
# This is done ONLY ONCE — final report card.
print("\n" + "=" * 60)
print("STEP G: Final evaluation on held-out TEST set")
print("=" * 60)

y_pred = best_pipeline.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)

print(f"\nTest Set Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=sorted(y.unique())))


# ── Step I: Confusion matrix plot ─────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred, labels=sorted(y.unique()))
fig, ax = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=sorted(y.unique()))
disp.plot(ax=ax, colorbar=True, cmap='Blues')
ax.set_title(f'Confusion Matrix — {best_name}\nTest Accuracy: {test_accuracy:.4f}')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
print("\nConfusion matrix saved to 'confusion_matrix.png'")


# ── Step J: Feature importance (Random Forest only) ───────────────────────────
classifier = best_pipeline.named_steps['classifier']
if hasattr(classifier, 'feature_importances_'):
    # Get feature names after preprocessing
    ohe         = best_pipeline.named_steps['preprocessor'].named_transformers_['cat']
    ohe_names   = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    all_names   = NUMERICAL_FEATURES + ohe_names

    importances = pd.Series(classifier.feature_importances_, index=all_names)
    importances = importances.sort_values(ascending=False).head(15)

    fig2, ax2 = plt.subplots(figsize=(9, 6))
    importances.plot(kind='bar', ax=ax2, color='steelblue')
    ax2.set_title(f'Top Feature Importances — {best_name}')
    ax2.set_ylabel('Importance')
    ax2.set_xlabel('Feature')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150)
    print("Feature importance saved to 'feature_importance.png'")

    print(f"\nTop 10 most important features:")
    print(importances.head(10).round(4).to_string())


# ── Step K: Cross-validation summary ──────────────────────────────────────────
print("\n" + "=" * 60)
print("CROSS-VALIDATION SUMMARY (all models)")
print("=" * 60)
for name, scores in cv_results.items():
    print(f"{name:25s}: {scores.mean():.4f} ± {scores.std():.4f}")


# ── Step L: Save the model ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP H: Saving model")
print("=" * 60)

# Save EVERYTHING needed for prediction in one object
save_data = {
    'pipeline'          : best_pipeline,       # Full pipeline (preprocessor + model)
    'model_name'        : best_name,
    'test_accuracy'     : test_accuracy,
    'cv_mean'           : cv_results[best_name].mean(),
    'cv_std'            : cv_results[best_name].std(),
    'feature_names'     : NUMERICAL_FEATURES + CATEGORICAL_FEATURES,
    'numerical_features': NUMERICAL_FEATURES,
    'categorical_features': CATEGORICAL_FEATURES,
    'target_classes'    : sorted(y.unique()),   # ['High', 'Low', 'Medium']
}

joblib.dump(save_data, MODEL_FILE)
print(f"✅ Model saved to '{MODEL_FILE}'")
print(f"\n   Model         : {best_name}")
print(f"   CV Accuracy   : {cv_results[best_name].mean():.4f} ± {cv_results[best_name].std():.4f}")
print(f"   Test Accuracy : {test_accuracy:.4f}")
print("\nNow run: python step3_verify_model.py")
