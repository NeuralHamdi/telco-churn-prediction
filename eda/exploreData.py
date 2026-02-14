# ============================================================================
# CUSTOMER CHURN PREDICTION USING XGBOOST
# ============================================================================

import sys
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from xgboost import XGBClassifier

sys.path.append("..")

# ============================================================================
# DATA LOADING AND CLEANING
# ============================================================================

# Load dataset
df = pd.read_csv("../dataset/data.csv")

# Fix TotalCharges column (convert to numeric)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print(df['TotalCharges'].isnull().sum())

# Drop rows with missing values
df.dropna(subset=['TotalCharges'], inplace=True)
print(df['TotalCharges'].isnull().sum())
print(df['TotalCharges'])

# Remove unnecessary columns
df.drop(columns=['customerID'], inplace=True)

# Convert target variable to binary (0 = No Churn, 1 = Churn)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

# Create new features
df['CLV'] = df['tenure'] * df['MonthlyCharges']  # Customer Lifetime Value
df['ChargeRatio'] = df['TotalCharges'] / (df['MonthlyCharges'] * df['tenure'] + 1)

# One-hot encode categorical variables
df = pd.get_dummies(df, drop_first=True)

# Check class distribution and dataset info
print(df['Churn'].value_counts())
print(df.info())

# ============================================================================
# DATA PREPARATION
# ============================================================================

# Separate features (X) and target (y)
X = df.drop('Churn', axis=1)
y = df['Churn']

# Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ============================================================================
# HANDLING CLASS IMBALANCE
# ============================================================================

# Apply SMOTE to balance the training data
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# ============================================================================
# FEATURE SCALING
# ============================================================================

# Normalize features to [0, 1] range
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train_smote)
X_test_scaled = scaler.transform(X_test)

# ============================================================================
# MODEL TRAINING
# ============================================================================

# Initialize XGBoost classifier
model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
    n_jobs=-1
)

# Train the model
model.fit(X_train_scaled, y_train_smote)

# ============================================================================
# PREDICTIONS
# ============================================================================

# Get probability predictions
y_probs = model.predict_proba(X_test_scaled)[:, 1]

# Apply custom threshold (0.6 instead of default 0.5)
threshold = 0.60
y_pred_tuned = (y_probs > threshold).astype(int)

# ============================================================================
# EVALUATION
# ============================================================================

# Print results
print(f"--- RESULTS WITH THRESHOLD {threshold} ---")
print(classification_report(y_test, y_pred_tuned))
print(f"Accuracy: {accuracy_score(y_test, y_pred_tuned):.4f}")

# Display confusion matrix
cm = confusion_matrix(y_test, y_pred_tuned)
print(f"\nConfusion Matrix:\n{cm}")