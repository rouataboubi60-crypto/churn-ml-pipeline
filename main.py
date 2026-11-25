
import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model
)


def main():
    """Exécuter le pipeline Machine Learning."""

    parser = argparse.ArgumentParser(
        description="Pipeline ML - Customer Churn"
    )

    parser.add_argument(
        "--data",
        default="Churn_Modelling.csv",
        help="Chemin du dataset"
    )

    parser.add_argument(
        "--model",
        default="classifier.joblib",
        help="Chemin du modèle sauvegardé"
    )

    parser.add_argument(
        "--action",
        choices=["train", "evaluate", "all"],
        default="all",
        help="Action à exécuter"
    )

    args = parser.parse_args()

    # Préparation des données
    X_train, X_test, y_train, y_test = prepare_data(
        args.data
    )

    # Entraînement et sauvegarde
    if args.action in ["train", "all"]:
        model = train_model(X_train, y_train)
        save_model(model, args.model)

    # Chargement et évaluation
    if args.action in ["evaluate", "all"]:
        model = load_model(args.model)
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
