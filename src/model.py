from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

from sklearn.metrics import f1_score
import numpy as np
def train_xgboost_model(X_train, y_train):
    """Initializes and trains the XGBoost classifier."""

    # Initialize XGBoost classifier with your specific parameters
    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        n_jobs=-1
    )

    print("Training XGBoost model...")
    # Train the model
    model.fit(X_train, y_train)
    print("Model training complete!")

    return model

import numpy as np
from sklearn.metrics import f1_score


import numpy as np
from sklearn.metrics import f1_score


def find_best_threshold(model, X_val, y_val):
    """Finds the threshold that maximizes validation F1-score."""

    y_probs = model.predict_proba(X_val)[:, 1]

    best_threshold = 0.50
    best_f1 = -1

    for threshold in np.arange(0.10, 0.91, 0.01):

        y_pred = (y_probs > threshold).astype(int)

        score = f1_score(y_val, y_pred, zero_division=0)

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    print("\n--- THRESHOLD OPTIMIZATION ---")
    print(f"Best threshold: {best_threshold:.2f}")
    print(f"Best validation F1-score: {best_f1:.4f}")

    return best_threshold

def evaluate_model(model, X_test, y_test, threshold=0.60):
    """Evaluates the model using a custom probability threshold."""

    # Get probability predictions for the positive class (Churn = 1)
    y_probs = model.predict_proba(X_test)[:, 1]

    # Apply your custom threshold (0.6 instead of default 0.5)
    y_pred_tuned = (y_probs > threshold).astype(int)

    # Print results
    print(f"\n--- RESULTS WITH THRESHOLD {threshold} ---")
    print(classification_report(y_test, y_pred_tuned))
    print(f"Accuracy: {accuracy_score(y_test, y_pred_tuned):.4f}")

    # Display confusion matrix
    cm = confusion_matrix(y_test, y_pred_tuned)
    print(f"\nConfusion Matrix:\n{cm}")
