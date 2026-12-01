import numpy as np
from LogisticRegression.gradient_descent import gradient_descent, print_cost_table

# Testeur sur la descente de gradient pour chaque maison
# avec un petit lot de donnees fictives
if __name__ == "__main__":

    X = np.array([
        [80, 75, 70, 85],
        [90, 85, 80, 90],
        [75, 80, 65, 70],
        [85, 90, 75, 80],
        [30, 40, 35, 45],
        [25, 30, 40, 35],
        [45, 35, 30, 40],
        [40, 45, 50, 30]
    ], dtype=float)

    X = X / 100

    y_true = np.array([
        "Gryffindor",
        "Gryffindor",
        "Gryffindor",
        "Gryffindor",
        "Slytherin",
        "Slytherin",
        "Ravenclaw",
        "Hufflepuff"
    ])

    houses = [
        "Gryffindor",
        "Hufflepuff",
        "Ravenclaw",
        "Slytherin"
    ]

    learning_rate = 0.1
    iterations = 3000

    all_costs = {}
    all_models = {}

    for house in houses:

        weights = np.zeros(X.shape[1])
        bias = 0.0

        weights, bias, cost_history = gradient_descent(
            X,
            y_true,
            house,
            weights,
            bias,
            learning_rate,
            iterations
        )

        all_costs[house] = cost_history

        all_models[house] = {
            "weights": weights,
            "bias": bias
        }

    # Affichage des 4 tableaux
    print_cost_table(all_costs)
