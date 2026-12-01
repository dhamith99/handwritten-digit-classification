from sklearn.neighbors import KNeighborsClassifier
from pathlib import Path
import joblib


def train_model(X_train, y_train):
    """Train the KNN classification model."""

    model = KNeighborsClassifier(n_neighbors=5)

    model.fit(X_train, y_train)

    return model


def save_model(model):
    """Save the trained model."""

    model_path = Path("models/knn_model.pkl")

    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)

    return model_path