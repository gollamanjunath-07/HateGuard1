import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from text_utils import clean_text


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "labeled_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "hate_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")

LABEL_NAMES = ["Hate Speech", "Offensive", "Safe"]


def train_and_save() -> None:
    """Train the 3-class hate speech classifier and persist model artifacts."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading dataset...")
    data = pd.read_csv(DATASET_PATH)

    if "tweet" not in data.columns or "class" not in data.columns:
        raise ValueError("Dataset must contain 'tweet' and 'class' columns.")

    X = data["tweet"].fillna("").apply(clean_text)

    # Dataset labels:
    # 0 -> Hate Speech
    # 1 -> Offensive
    # 2 -> Safe (Neither)
    y = data["class"].astype(int)

    print("\nDataset shape:", data.shape)
    print("Class distribution:\n", y.value_counts().sort_index())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print(f"\nTraining records: {len(X_train)}")
    print(f"Testing records:  {len(X_test)}")

    print("\nCreating TF-IDF features...")
    vectorizer = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print("TF-IDF shape:", X_train_tfidf.shape)

    print("\nTraining Logistic Regression classifier...")
    model = LogisticRegression(
        max_iter=1000,
        C=1.2,
        class_weight="balanced",
    )
    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, predictions)

    print("\n===================================")
    print("MODEL PERFORMANCE")
    print("===================================")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=LABEL_NAMES,
        )
    )

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print("\n===================================")
    print("MODEL SAVED SUCCESSFULLY")
    print("===================================")
    print(f"Model:      {MODEL_PATH}")
    print(f"Vectorizer: {VECTORIZER_PATH}")


if __name__ == "__main__":
    train_and_save()
