
# Logique du fichier predict:
# - lire les arguments en ligne de commande
# - charger les poids du modele depuis le fichier .json
# - calculer les proba des maisons
# - generer le fichier houses.csv

import argparse
import json
import numpy as np
import pandas as pd
from LogisticRegression.maths import Maths

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box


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


def predict_houses(X_data, means, stds, models):
    """
    Predict house probabilities using the logistic regression model.
    """

    # Standardize features
    standardized_data = (X_data - means) / stds
    probabilities = {}

    # Calculate probabilities for each model
    for house, model in models.items():
        weights = np.array(model['weights'])
        bias = model['bias']

        z = Maths.calculate_z(standardized_data, weights, bias)

        probs = Maths.sigmoid(z)
        probabilities[house] = probs

    return np.array(list(probabilities.values())).T  # Transpose to have houses as rows


def generate_csv(predicted_houses, output_path='houses.csv'):
    """
    Generate a CSV file with predicted houses.
    """

    results_df = pd.DataFrame({
        'Index': np.arange(len(predicted_houses)),
        'House': predicted_houses,
    })
    results_df.to_csv(output_path, index=False)
    return output_path


def display_house_statistics(probabilities, houses, predicted_houses):

    table = Table(
        title="Répartition des maisons prédites",
        box=box.ROUNDED,
        show_lines=True
    )

    table.add_column("Maison", style="bold")
    table.add_column("Élèves", justify="right")
    table.add_column("Répartition", justify="right")
    table.add_column("Probabilité moyenne", justify="right")

    total = len(predicted_houses)

    house_colors = {
        "Gryffindor": "red",
        "Hufflepuff": "yellow",
        "Ravenclaw": "blue",
        "Slytherin": "green"
    }

    for i, house in enumerate(houses):

        count = np.sum(predicted_houses == house)
        percentage = count / total * 100 if total else 0
        mean_probability = np.mean(probabilities[:, i]) * 100

        color = house_colors.get(house, "white")

        table.add_row(
            f"[{color}]{house}[/{color}]",
            str(count),
            f"{percentage:.1f} %",
            f"{mean_probability:.1f} %"
        )

    console.print()
    console.print(table)


def display_predictions(indices, probabilities, houses, predicted_houses):

    table = Table(
        title="Prédictions individuelles",
        box=box.ROUNDED,
        show_lines=True
    )

    table.add_column("Index", justify="center", style="dim")

    for house in houses:
        table.add_column(house, justify="right")

    table.add_column("Maison prédite", style="bold")

    house_colors = {
        "Gryffindor": "red",
        "Hufflepuff": "yellow",
        "Ravenclaw": "blue",
        "Slytherin": "green"
    }

    for i, index in enumerate(indices):

        row = [str(index)]

        for probability in probabilities[i]:
            row.append(f"{probability * 100:.1f} %")

        predicted = predicted_houses[i]
        color = house_colors.get(predicted, "white")

        row.append(f"[{color}]{predicted}[/{color}]")

        table.add_row(*row)

    console.print()
    console.print(table)


def display_export_success(path, total):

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
    # 2. Load dataset and model weights
    # ---------------------------------

    df = pd.read_csv(dataset_path)
    model_data = load_model_weights(weights_path)

    features = model_data['features']
    means = np.array(model_data['means'])
    stds = np.array(model_data['stds'])
    models = model_data['models']
    houses = list(models.keys())

    # ---------------------------------
    # 3. Predict house probabilities
    # ---------------------------------

    X_data = df[features].values
    probabilities = predict_houses(X_data, means, stds, models)
    predicted_indices = np.argmax(probabilities, axis=1)
    predicted_houses = np.array(list(models.keys()))[predicted_indices]

    # ---------------------------------
    # 4. Display prediction statistics
    # ---------------------------------

    display_house_statistics(
        probabilities,
        houses,
        predicted_houses
    )

    display_predictions(
        np.arange(len(predicted_houses)),
        probabilities,
        houses,
        predicted_houses
    )

    # ---------------------------------
    # 5. Generate CSV file with predictions
    # ---------------------------------

    create_csv = generate_csv(predicted_houses, output_path='houses.csv')
    display_export_success(create_csv, len(predicted_houses))
