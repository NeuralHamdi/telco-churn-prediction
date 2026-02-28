# Look how clean this import is now!
from src import Data_clean, engineer_features, prepare_and_scale_data, train_xgboost_model, evaluate_model


def main():
    print("=" * 60)
    print("  STARTING CUSTOMER CHURN PREDICTION PIPELINE")
    print("=" * 60)

    # 1. Define the path to your dataset
    # (Make sure your CSV is inside a folder named 'data' next to main.py)
    data_path = "dataset/data.csv"

    # 2. Data Loading and Cleaning
    print("\n Step 1 Loading and Cleaning Data...")
    df = Data_clean(data_path)  # Using your new function name!

    # 3. Feature Engineering
    print("\n Step 2 Engineering Features...")
    df = engineer_features(df)

    # 4. Data Preparation
    print("\n Step 3 Preparing and Scaling Data (SMOTE & Scaling)...")
    X_train_scaled, X_test_scaled, y_train_smote, y_test = prepare_and_scale_data(df, target_col='Churn')

    # 5. Model Training
    print("\n Step 4 Training the XGBoost Model...")
    model = train_xgboost_model(X_train_scaled, y_train_smote)

    # 6. Model Evaluation
    print("\n Step 5 Evaluating the Model...")
    evaluate_model(model, X_test_scaled, y_test, threshold=0.60)

    print("\n" + "=" * 60)
    print(" PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()