from src.data_cleaning import load_data, clean_data
from src.feature_engineering import create_features
from src.feature_selection import select_features
from src.data_split import split_data

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib


def main():

    print("Loading Dataset...")

    df = load_data("data/student_performance.csv")

    print("Cleaning Data...")
    df = clean_data(df)

    print("Feature Engineering...")
    df = create_features(df)

    print("Feature Selection...")
    X, y = select_features(df)

    print("Data Splitting...")
    X_train, X_test, y_train, y_test = split_data(X, y)

    print("Training Model...")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    print("Predicting...")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {accuracy:.2f}")

    joblib.dump(
        model,
        "artifacts/models/student_grade_model.pkl"
    )

    print("Model Saved Successfully!")


if __name__ == "__main__":
    main()