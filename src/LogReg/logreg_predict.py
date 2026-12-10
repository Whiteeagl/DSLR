
# Logique du fichier predict:
# - lire les arguments en ligne de commande
# - charger les poids du modele depuis le fichier .json
# - calculer les proba des maisons
# - generer le fichier houses.csv

import argparse
import json
import numpy as np
import pandas as pd

from DataManagement.stats import Stats
from DataManagement.data_preprocessor import DataPreprocessor as DP

from LogisticRegression.maths import Maths

from rich.panel import Panel
from rich.console import Console

console = Console()

def parser_args() -> argparse.Namespace:
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser(
        prog="logreg_predict",
        description="Predict house using logistic regression model."
    )

    parser.add_argument(
        "dataset",
        help="Path to the dataset file (CSV format)."
    )
    parser.add_argument(
        "weights",
        help="Path to the weights file (JSON format)."
    )

    return parser.parse_args()


def load_model_weights(weights_path):
    """
    Load model weights from a JSON file.
    """
    with open(weights_path, 'r') as f:
        weights_data = json.load(f)
    return weights_data


def predict_houses(X_data, preprocessor, models):
    """
    Predict house probabilities using the logistic regression model.
    """

    # Standardize features
    standardized_data = preprocessor.transform(X_data)
    probabilities = {}

    # Calculate probabilities for each model
    for house, model in models.items():
        weights = np.array(model['weights'])
        bias = model['bias']

        z = Maths.calculate_z(standardized_data, weights, bias)

        probs = Maths.sigmoid(z)
        probabilities[house] = probs

    # Transpose to have houses as rows
    return np.array(list(probabilities.values())).T


def generate_csv(predicted_houses, output_path='houses.csv'):
    """
    Generate a CSV file with predicted houses.
    """

    results_df = pd.DataFrame({
        'Index': np.arange(len(predicted_houses)),
        'Hogwarts House': predicted_houses,
    })
    results_df.to_csv(output_path, index=False)
    return output_path

def display_export_success(path, total):
    """
    Display a success message after generating the CSV file.
    """
    console.print()
    console.print(Panel(
        f"[bold green]Fichier généré avec succès ![/bold green]\n\n"
        f"Fichier : [cyan]{path}[/cyan]\n"
        f"Nombre de prédictions : [bold]{total}[/bold]",
        title="Export CSV",
        border_style="green"
    ))


if __name__ == "__main__":

    # ---------------------------------
    # 1. Parse command line arguments
    # ---------------------------------

    args = parser_args()
    dataset_path = args.dataset
    weights_path = args.weights

    # ---------------------------------
    # 2. Load dataset and model weights/normalizer
    # ---------------------------------

    df = pd.read_csv(dataset_path)
    model_data = load_model_weights(weights_path)

    features = model_data['features']
    means = np.array(model_data['means'])
    stds = np.array(model_data['stds'])
    models = model_data['models']
    houses = list(models.keys())

    stats_data = Stats(df[features])
    _dp = DP(stats_data)

    _dp.cleaner.load_parameters(
        fill_values=model_data["fill_values"],
        bounds=model_data["bounds"],
        columns=model_data["features"]
    )
    _dp.normalizer.load_parameters(
        means=means,
        stds=stds
    )
    _dp.is_fitted = True

    # ---------------------------------
    # 3. Predict house probabilities
    # ---------------------------------

    probabilities = predict_houses(stats_data, _dp, models)
    predicted_indices = np.argmax(probabilities, axis=1)
    predicted_houses = np.array(list(models.keys()))[predicted_indices]

    # ---------------------------------
    # 4. Generate CSV file with predictions
    # ---------------------------------

    create_csv = generate_csv(predicted_houses, output_path='houses.csv')
    display_export_success(create_csv, len(predicted_houses))