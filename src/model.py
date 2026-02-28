from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix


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