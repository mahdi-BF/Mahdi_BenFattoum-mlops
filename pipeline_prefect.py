import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

# Dossier du projet
PROJECT_DIR = Path(__file__).resolve().parent


# ==================================================
# TASK 1 : Installation des dependances
# ==================================================


@task(name="Install Dependencies")
def install_dependencies():
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )
    print("Dependencies installed successfully!")


# ==================================================
# TASK 2 : Formatage du code
# ==================================================


@task(name="Format Code")
def format_code():
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "black",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
            "test_pipeline.py",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )
    print("Code formatting completed!")


# ==================================================
# TASK 3 : Qualite du code
# ==================================================


@task(name="Check Code Quality")
def check_code_quality():
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=88",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )
    print("Code quality check completed!")


# ==================================================
# TASK 4 : Securite du code
# ==================================================


@task(name="Check Code Security")
def check_code_security():
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "bandit",
            "-q",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )
    print("Security check completed!")


# ==================================================
# TASK 5 : Tests unitaires
# ==================================================


@task(name="Run Unit Tests")
def run_unit_tests():
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "test_pipeline.py",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )
    print("Unit tests completed!")


# ==================================================
# TASK 6 : Preparation des donnees
# ==================================================


@task(name="Prepare Data")
def prepare_data_task():
    x_train, x_test, y_train, y_test = prepare_data()

    print("Data preparation completed!")

    return x_train, x_test, y_train, y_test


# ==================================================
# TASK 7 : Entrainement du modele
# ==================================================


@task(name="Train Model")
def train_model_task(x_train, y_train):
    model = train_model(x_train, y_train)

    print("Model training completed!")

    return model


# ==================================================
# TASK 8 : Sauvegarde du modele
# ==================================================


@task(name="Save Model")
def save_model_task(model):
    save_model(model)
    print("Model saved successfully!")


# ==================================================
# TASK 9 : Chargement du modele
# ==================================================


@task(name="Load Model")
def load_model_task():
    model = load_model()

    print("Model loaded successfully!")

    return model


# ==================================================
# TASK 10 : Evaluation du modele
# ==================================================


@task(name="Evaluate Model")
def evaluate_model_task(model, x_test, y_test):
    accuracy = evaluate_model(model, x_test, y_test)

    print(f"Model evaluation completed! Accuracy: {accuracy}")

    return accuracy


# ==================================================
# TASK 11 : Prediction
# ==================================================


@task(name="Predict Model")
def predict_model_task(model, x_test):
    predictions = model.predict(x_test)

    print("Predictions completed!")
    print("First 10 predictions:", predictions[:10])

    return predictions


# ==================================================
# TASK 12 : Clean Generated Files
# ==================================================


@task(name="Clean Generated Files")
def clean_generated_files():
    generated_files = ["model.joblib", "scaler.joblib"]

    for filename in generated_files:
        file_path = PROJECT_DIR / filename

        if file_path.exists():
            file_path.unlink()
            print(f"{filename} deleted successfully!")
        else:
            print(f"{filename} does not exist.")


# ==================================================
# TASK 13 : Start FastAPI
# ==================================================


@task(name="Start FastAPI")
def start_api():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )


# ==================================================
# TASK 14 : Start Streamlit
# ==================================================


@task(name="Start Streamlit")
def start_streamlit():
    subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "streamlit_app.py",
            "--server.port",
            "8501",
        ],
        cwd=PROJECT_DIR,
    )
    print("Streamlit started on port 8501!")


# ==================================================
# FLOW 1 : CODE
# ==================================================


@flow(name="code")
def code_flow():
    install_dependencies()
    format_code()
    check_code_quality()
    check_code_security()
    run_unit_tests()


# ==================================================
# FLOW 2 : TRAIN
# ==================================================


@flow(name="train")
def train_flow():
    install_dependencies()

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)


# ==================================================
# FLOW 3 : EVALUATE
# ==================================================


@flow(name="evaluate")
def evaluate_flow():
    install_dependencies()

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    evaluate_model_task(model, x_test, y_test)


# ==================================================
# FLOW 4 : ALL
# ==================================================


@flow(name="all")
def all_flow():
    code_flow()

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)

    loaded_model = load_model_task()

    evaluate_model_task(loaded_model, x_test, y_test)


# ==================================================
# FLOW 5 : INSTALL
# ==================================================


@flow(name="install")
def install_flow():
    install_dependencies()


# ==================================================
# FLOW 6 : CLEAN
# ==================================================


@flow(name="clean")
def clean_flow():
    clean_generated_files()


# ==================================================
# FLOW 7 : PREDICT
# ==================================================


@flow(name="predict")
def predict_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    predict_model_task(model, x_test)


# ==================================================
# FLOW 8 : API
# ==================================================


@flow(name="api")
def api_flow():
    start_api()


# ==================================================
# FLOW 9 : FULL APPLICATION
# ==================================================


@flow(name="full_app")
def full_app_flow():
    start_api()
    start_streamlit()


# ==================================================
# EXECUTION PRINCIPALE
# ==================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Machine Learning Pipeline avec Prefect"
    )

    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "code",
            "install",
            "clean",
            "predict",
            "api",
            "full_app",
        ],
        required=True,
        help="Flow a executer",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow in ["train", "entrainement"]:
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "code":
        code_flow()

    elif args.flow == "install":
        install_flow()

    elif args.flow == "clean":
        clean_flow()

    elif args.flow == "predict":
        predict_flow()

    elif args.flow == "api":
        api_flow()

    elif args.flow == "full_app":
        full_app_flow()
