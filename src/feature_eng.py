import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE


def engineer_features(df):
    """Creates new features and converts text columns to numbers."""

    # 1. Create new features
    df['CLV'] = df['tenure'] * df['MonthlyCharges']
    df['ChargeRatio'] = df['TotalCharges'] / ((df['MonthlyCharges'] * df['tenure']) + 1)

    # 2. One-hot encode categorical variables (convert text to 1s and 0s)
    df = pd.get_dummies(df, drop_first=True)

    print("Features engineered successfully!")
    return df


def prepare_and_scale_data(df, target_col='Churn'):
    """Splits the data, balances it with SMOTE, and scales the features."""

    # 1. Separate features (X) and target (y)
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    # 2. Split into training (80%) and testing (20%) sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Handle class imbalance using SMOTE (only on training data!)
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    # 4. Feature Scaling (Normalize features to [0, 1] range)
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train_smote)
    X_test_scaled = scaler.transform(X_test)

    print("Data split, balanced, and scaled successfully!")

    # Return all the prepared pieces needed for the model
    return X_train_scaled, X_test_scaled, y_train_smote, y_test