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
    """Splits data into train, validation and test sets."""

    # 1. Separate features and target
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    # 2. First split: 80% train+validation, 20% test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 3. Second split: 60% train, 20% validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=0.25,
        random_state=42,
        stratify=y_train_val
    )

    # 4. Scale using training data only
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # 5. Apply SMOTE only to training data
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(
        X_train_scaled, y_train
    )

    print("Data split into Train, Validation and Test.")
    print("SMOTE applied only to training data.")

    return (
        X_train_smote,
        X_val_scaled,
        X_test_scaled,
        y_train_smote,
        y_val,
        y_test
    )
