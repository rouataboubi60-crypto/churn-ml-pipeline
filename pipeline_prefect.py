import argparse
import subprocess
import sys

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

# ==========================================
# 1. TASKS MACHINE LEARNING
# ==========================================


@task(name="prepare-data")
def prepare_task():
    """Charger et préparer les données."""
    return prepare_data("Churn_Modelling.csv")


@task(name="train-model")
def train_task(X_train, y_train):
    """Entraîner le modèle Random Forest."""
    return train_model(X_train, y_train)


@task(name="save-model")
def save_task(model):
    """Sauvegarder le modèle entraîné."""
    save_model(model, "classifier.joblib")


@task(name="load-model")
def load_task():
    """Charger le modèle sauvegardé."""
    return load_model("classifier.joblib")


@task(name="evaluate-model")
def evaluate_task(model, X_test, y_test):
    """Évaluer le modèle Machine Learning."""
    return evaluate_model(model, X_test, y_test)


# ==========================================
# 2. INSTALLATION DES DEPENDANCES
# ==========================================


@task(name="install-dependencies")
def install_dependencies_task():
    """Installer les dépendances du projet."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        ],
        check=True,
    )


# ==========================================
# 3. TASKS DE CONTROLE DU CODE
# ==========================================


@task(name="format-code")
def format_code_task():
    """Formater les fichiers Python avec Black."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "black",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


@task(name="quality-code")
def quality_code_task():
    """Vérifier la qualité du code avec Flake8."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=88",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


@task(name="security-code")
def security_code_task():
    """Analyser la sécurité du code avec Bandit."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "-ll",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=True,
    )


@task(name="unit-tests")
def unit_test_task():
    """Exécuter les tests unitaires avec Pytest."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "test_model_pipeline.py",
            "-v",
        ],
        check=True,
    )


# ==========================================
# 4. FLOWS PREFECT
# ==========================================


@flow(name="train")
def flow_train():
    """Préparer les données et entraîner le modèle."""
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    return model


@flow(name="evaluate")
def flow_evaluate():
    """Charger et évaluer le modèle sauvegardé."""
    X_train, X_test, y_train, y_test = prepare_task()

    model = load_task()
    accuracy = evaluate_task(model, X_test, y_test)

    return accuracy


@flow(name="code")
def flow_code():
    """Exécuter les contrôles de qualité du code."""
    format_code_task()
    quality_code_task()
    security_code_task()
    unit_test_task()


@flow(name="all")
def flow_all():
    """Exécuter les contrôles et le pipeline ML complet."""

    install_dependencies_task()

    flow_code()

    X_train, X_test, y_train, y_test = prepare_task()

    model = train_task(X_train, y_train)

    save_task(model)

    accuracy = evaluate_task(model, X_test, y_test)

    return accuracy


# ==========================================
# 5. EXECUTION DES FLOWS DEPUIS LE TERMINAL
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Pipeline MLOps avec Prefect")

    parser.add_argument(
        "--flow",
        choices=["all", "train", "evaluate", "code"],
        required=True,
        help="Choisir le flow Prefect à exécuter",
    )

    args = parser.parse_args()

    if args.flow == "all":
        flow_all()

    elif args.flow == "train":
        flow_train()

    elif args.flow == "evaluate":
        flow_evaluate()

    elif args.flow == "code":
        flow_code()
