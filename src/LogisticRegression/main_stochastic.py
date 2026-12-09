
import numpy as np

from LogisticRegression.maths import Maths
from LogisticRegression.stochastic_gradient_descent import StochasticGradientDescent


def main():

    # ==========================================
    # 1. DATASET FICTIF
    # ==========================================

    # Deux features par observation
    X = np.array([
        [1.0, 2.0],
        [1.5, 1.8],
        [2.0, 1.0],
        [2.5, 2.0],
        [3.0, 1.5],
        [3.5, 2.5],
        [6.0, 5.0],
        [6.5, 6.0],
        [7.0, 5.5],
        [7.5, 6.5],
        [8.0, 7.0],
        [9.0, 6.0]
    ])

    # Labels
    y_true = np.array([
        "Gryffindor",
        "Gryffindor",
        "Gryffindor",
        "Gryffindor",
        "Gryffindor",
        "Gryffindor",
        "Slytherin",
        "Slytherin",
        "Slytherin",
        "Slytherin",
        "Slytherin",
        "Slytherin"
    ])

    house = "Gryffindor"

    # ==========================================
    # 2. INITIALISATION DES PARAMETRES
    # ==========================================

    np.random.seed(42)

    weights = np.random.randn(X.shape[1]) * 0.01
    bias = 0.0

    learning_rate = 0.01
    epochs = 3000

    print("\n========== INITIALISATION ==========")

    print(f"Dataset : {len(X)} observations")
    print(f"Features : {X.shape[1]}")
    print(f"Maison entraînée : {house}")
    print(f"Learning rate : {learning_rate}")
    print(f"Epochs : {epochs}")

    print(f"\nPoids initiaux : {weights}")
    print(f"Biais initial : {bias}")

    # ==========================================
    # 3. COUT INITIAL
    # ==========================================

    z_initial = Maths.calculate_z(X, weights, bias)
    predictions_initial = Maths.sigmoid(z_initial)

    initial_cost = Maths.binary_cross_entropy(
        y_true,
        predictions_initial,
        house
    )

    print(f"\nCoût initial : {initial_cost:.6f}")

    # ==========================================
    # 4. ENTRAINEMENT SGD
    # ==========================================

    sgd = StochasticGradientDescent(
        X=X,
        y_true=y_true,
        house=house,
        weights=weights,
        bias=bias,
        learning_rate=learning_rate,
        epochs=epochs
    )

    trained_weights, trained_bias, cost_history = (
        sgd.stochastic_gradient_descent()
    )

    # ==========================================
    # 5. AFFICHAGE DES RESULTATS
    # ==========================================

    print("\n========== RESULTATS SGD ==========")

    print(f"Poids finaux : {trained_weights}")
    print(f"Biais final : {trained_bias}")

    print(f"Coût initial : {initial_cost:.6f}")
    print(f"Coût final : {cost_history[-1]:.6f}")

    print(f"Nombre de mises à jour : {epochs * len(y_true)}")

    # ==========================================
    # 6. TABLEAU D'EVOLUTION DU COUT
    # ==========================================

    sgd.print_cost_table()

    # ==========================================
    # 7. TEST DES PREDICTIONS
    # ==========================================

    z_final = Maths.calculate_z(
        X,
        trained_weights,
        trained_bias
    )

    predictions = Maths.sigmoid(z_final)

    predicted_classes = np.where(
        predictions >= 0.5,
        house,
        "Slytherin"
    )

    print("\n========== PREDICTIONS ==========")

    for i in range(len(X)):

        print(
            f"Observation {i + 1:02d} | "
            f"Vraie maison : {y_true[i]:12s} | "
            f"Prédiction : {predicted_classes[i]:12s} | "
            f"Probabilité Gryffindor : {float(np.asarray(predictions[i]).squeeze() * 100):.1f}%"
        )


if __name__ == "__main__":
    main()
