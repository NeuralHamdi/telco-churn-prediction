
from src import (
    Data_clean,
    engineer_features,
    prepare_and_scale_data,
    train_xgboost_model,
    evaluate_model,
    find_best_threshold
)


def main():

    print("=" * 60)
    print("  STARTING CUSTOMER CHURN PREDICTION PIPELINE")
    print("=" * 60)

    data_path = "dataset/data.csv"

    # 1. Data Cleaning
    print("\nStep 1: Loading and Cleaning Data...")
    df = Data_clean(data_path)

    # 2. Feature Engineering
    print("\nStep 2: Engineering Features...")
    df = engineer_features(df)

    # 3. Data Preparation
    print("\nStep 3: Preparing Data...")

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = prepare_and_scale_data(df, target_col='Churn')

    # 4. Model Training
    print("\nStep 4: Training XGBoost...")
    model = train_xgboost_model(X_train, y_train)

    # 5. Threshold Optimization
    print("\nStep 5: Optimizing Decision Threshold...")

    best_threshold = find_best_threshold(
        model,
        X_val,
        y_val
    )

    # 6. Final Evaluation
    print("\nStep 6: Final Model Evaluation on Test Data...")

    evaluate_model(
        model,
        X_test,
        y_test,
        threshold=best_threshold
    )

    print("\n" + "=" * 60)
    print(" PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
