import numpy as np

from src.data_loader import load_data, split_data
from src.train_model import train_model
from src.evaluate_model import evaluate_model


def test_load_data():
    X, y = load_data()

    assert X.shape == (1797, 64)
    assert y.shape == (1797,)
    assert len(np.unique(y)) == 10


def test_split_data():
    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X_train) == 1437
    assert len(X_test) == 360
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_train_model():
    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    model = train_model(X_train, y_train)

    predictions = model.predict(X_test)

    assert len(predictions) == len(y_test)


def test_model_evaluation():
    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    model = train_model(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)

    assert metrics["accuracy"] >= 0.90

    for value in metrics.values():
        assert 0 <= value <= 1

def test_confusion_matrix(tmp_path, monkeypatch):
    from src.evaluate_model import save_confusion_matrix

    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    model = train_model(X_train, y_train)

    monkeypatch.chdir(tmp_path)

    output_path = save_confusion_matrix(
        model, X_test, y_test
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0