import numpy as np
from model_pipeline import train_model


def test_train_model():
    # Données de test simples
    X_train = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]])

    y_train = np.array([0, 0, 0, 1, 1, 1])

    # Entraîner le modèle
    model = train_model(X_train, y_train)

    # Vérifier que le modèle est entraîné
    assert model is not None
    assert hasattr(model, "predict")

    # Vérifier la prédiction
    predictions = model.predict(X_train)

    assert len(predictions) == len(y_train)
