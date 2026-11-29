import numpy as np
import pandas as pd
import pytest

from model_pipeline import (
    load_data,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


@pytest.fixture
def sample_data(tmp_path):
    data = pd.DataFrame(
        {
            "RowNumber": range(1, 11),
            "CustomerId": range(100, 110),
            "Surname": ["Test"] * 10,
            "Geography": ["France"] * 10,
            "Gender": ["Male", "Female"] * 5,
            "CreditScore": range(600, 610),
            "Age": range(25, 35),
            "Tenure": range(1, 11),
            "Balance": [1000.0 + i for i in range(10)],
            "NumOfProducts": [1, 2] * 5,
            "HasCrCard": [1, 0] * 5,
            "IsActiveMember": [1, 0] * 5,
            "EstimatedSalary": [30000.0 + i * 100 for i in range(10)],
            "Exited": [0, 1] * 5,
        }
    )

    path = tmp_path / "test_data.csv"
    data.to_csv(path, index=False)
    return path


def test_load_data(sample_data):
    data = load_data(str(sample_data))
    assert not data.empty
    assert "Exited" in data.columns


def test_load_data_file_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(str(tmp_path / "missing.csv"))


def test_prepare_data(sample_data, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    x_train, x_test, y_train, y_test = prepare_data(str(sample_data))

    assert len(x_train) == 8
    assert len(x_test) == 2
    assert len(y_train) == 8
    assert len(y_test) == 2
    assert (tmp_path / "scaler.joblib").exists()


def test_prepare_data_invalid_file(tmp_path):
    path = tmp_path / "invalid.csv"
    pd.DataFrame({"Gender": ["Male"]}).to_csv(path, index=False)

    with pytest.raises(KeyError):
        prepare_data(str(path))


def test_train_model():
    x_train = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]])
    y_train = np.array([0, 0, 0, 1, 1, 1])

    model = train_model(x_train, y_train)

    assert model is not None
    assert len(model.predict(x_train)) == len(y_train)


def test_train_model_invalid():
    with pytest.raises(ValueError):
        train_model(np.array([]), np.array([]))


def test_evaluate_model():
    x_train = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]])
    y_train = np.array([0, 0, 0, 1, 1, 1])

    model = train_model(x_train, y_train)
    accuracy = evaluate_model(model, x_train, y_train)

    assert 0 <= accuracy <= 1


def test_evaluate_model_invalid():
    x_train = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)

    with pytest.raises(ValueError):
        evaluate_model(model, x_train, np.array([0]))


def test_save_and_load_model(tmp_path):
    x_train = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]])
    y_train = np.array([0, 0, 0, 1, 1, 1])

    model = train_model(x_train, y_train)
    model_path = tmp_path / "test_model.joblib"

    save_model(model, str(model_path))
    loaded_model = load_model(str(model_path))

    assert model_path.exists()
    assert np.array_equal(model.predict(x_train), loaded_model.predict(x_train))


def test_load_model_file_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "missing.joblib"))
