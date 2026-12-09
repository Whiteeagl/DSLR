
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
from LogReg.display_class import DisplayClass
from LogisticRegression.maths import Maths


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
