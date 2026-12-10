from LogReg.logreg_train import LogisticTrain
from LogReg.logreg_predict import (parser_args,
                                    load_model_weights,
                                    predict_houses,
                                    generate_csv)
from DataManagement.stats import Stats
from DataManagement.data_preprocessor import DataPreprocessor as DP
from LogisticRegression.maths import Maths
from macro import COMPARATOR_FILE, HOUSE_COL_KEY, FEATURES


import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# AFFICHAGE MATPLOTLIB
def display_matplotlib_comparison(all_models, reference_house="Gryffindor"):
    """
    Génère deux graphiques côte à côte :
    - À gauche : Courbes de convergence de la Log-Loss (normalisées sur 100%)
    - À droite : Temps d'exécution et Accuracy par algorithme
    """
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    colors = {"Batch": "#3498db", "Stochastic": "#e74c3c", "Mini-Batch": "#2ecc71"}

    # --- GRAPHIQUE 1 : Convergence de la fonction de coût ---
    for label, data in all_models.items():
        
        cost_history = np.array(data["models"][reference_house].cost_history)

        # Si Mini-Batch a enregistré le coût de chaque mini-batch (ex: 5000 points),
        # on calcule la moyenne par époque (par paquets de 50) pour lisser la courbe !
        if label == "Mini-Batch" and len(cost_history) > 200:
            cost_history = np.mean(cost_history[:len(cost_history) - len(cost_history) % 50].reshape(-1, 50), axis=1)

        x_progress = np.linspace(0, 100, len(cost_history))
        ax1.plot(x_progress, cost_history, label=f"{label} (LR={data['lr']})", color=colors.get(label), linewidth=2)


    ax1.set_title(f"Convergence de la Log-Loss ({reference_house})", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Progression de l'entraînement (%)", fontsize=11)
    ax1.set_ylabel("Coût (Log-Loss)", fontsize=11)
    ax1.legend(frameon=True, facecolor="white")

    # --- GRAPHIQUE 2 : Temps d'exécution vs Accuracy ---
    labels = list(all_models.keys())
    times = [all_models[k]["time"] for k in labels]
    accuracies = [all_models[k]["accuracy"] for k in labels]
    bar_colors = [colors.get(k, "#95a5a6") for k in labels]

    bars = ax2.bar(labels, times, color=bar_colors, width=0.5, alpha=0.85)
    ax2.set_title("Temps d'exécution & Précision finale", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Temps d'exécution (secondes)", fontsize=11)

    # Ajout d'une marge en haut pour que le texte au-dessus des barres ne déborde pas
    ax2.set_ylim(0, max(times) * 1.2)

    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            height + (max(times) * 0.02),
            f"{height:.3f} s\n({acc:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold"
        )

    plt.tight_layout()
    plt.savefig("performance_comparison.png", dpi=150)
    plt.show()


def calculate_accuracy(csv, model_path):

    model_data = load_model_weights(model_path)
    
    features = model_data['features']
    means = np.array(model_data['means'])
    stds = np.array(model_data['stds'])
    models = model_data['models']
    houses = list(models.keys())

    stats_data = Stats(csv[features])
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
    #    Predict house probabilities
    # ---------------------------------

    probabilities = predict_houses(stats_data, _dp, models)
    predicted_indices = np.argmax(probabilities, axis=1)
    predicted_houses = np.array(list(models.keys()))[predicted_indices]

    predicted_h = predicted_houses
    original_h = csv[HOUSE_COL_KEY].to_numpy()

    a = (predicted_h == original_h).astype(int)
    return (Maths.external_sum(a) / len(a)) * 100


if __name__ == "__main__":

    _a = sys.argv
    if len(_a) != 2:
        raise ValueError("format commande incorrect")

    _csv = _a[1]
    _r_csv = pd.read_csv(_csv)

    configs = [
        {"label": "Batch", "algo": "batch", "lr": 0.1, "it": 5000, "epochs": 5000},
        {"label": "Stochastic", "algo": "stochastic", "lr": 0.01, "it": 5, "epochs": 5},
        {"label": "Mini-Batch", "algo": "mini-batch", "lr": 0.1, "it": 100, "epochs": 100},
    ]

    all_models = {}

    for cfg in configs:
        trainer = LogisticTrain(csv_file=_csv)
        
        start = time.perf_counter()
        trainer.train(
            learning_rate=cfg["lr"],
            algorithm=cfg["algo"],
            iterations=cfg["it"],
            epochs=cfg["epochs"],
            classes=FEATURES,
            save=True,
            save_file=COMPARATOR_FILE
        )
        duration = time.perf_counter() - start

        all_models[cfg["label"]] = {
            "models": trainer.models,
            "time": duration,
            "lr": cfg["lr"],
            "accuracy": calculate_accuracy(_r_csv, COMPARATOR_FILE)  # À remplacer par l'appel à ta fonction d'accuracy
        }
    
    display_matplotlib_comparison(all_models)
