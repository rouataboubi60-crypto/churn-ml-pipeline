from model_pipeline import prepare_data


def test_prepare_data():
    """Vérifier la préparation des données."""

    X_train, X_test, y_train, y_test = prepare_data(
        "Churn_Modelling.csv"
    )

    assert len(X_train) == 8000
    assert len(X_test) == 2000

    assert len(y_train) == 8000
    assert len(y_test) == 2000

    assert X_train.shape[1] == 9
    assert X_test.shape[1] == 9
