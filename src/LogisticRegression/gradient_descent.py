import numpy as np
from LogisticRegression.maths import calculate_z, sigmoid, binary_cross_entropy, external_mean


# Calcul de la descente de gradient
def gradient_descent(X, y_true, house, bias, weights, learning_rate, it):
    total = len(y_true)
    y_binary = (y_true == house).astype(int)

    for _ in range(it):
        z = calculate_z(X, weights, bias)
        y_pred = sigmoid(z)

        log_loss = binary_cross_entropy(y_true, y_pred, house)
        print(f"Cost: {log_loss}")

        errors = y_pred - y_binary

        # Weights gradient
        gw = np.dot(X.T, errors) / total

        # Bias gradient
        gb = external_mean(errors)

        # Mise a jour des poids et du bias
        weights -= learning_rate * gw
        bias -= learning_rate * gb

    return weights, bias


if __name__ == "__main__":
    # Fake dataset: 8 students, 4 features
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

    # Normalize the features for this test
    X = X / 100

    # Real houses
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

    # Training parameters
    house = "Gryffindor"
    weights = np.zeros(X.shape[1])
    bias = 0.0

    learning_rate = 0.1
    iterations = 1000

    # Initial cost
    initial_predictions = sigmoid(np.dot(X, weights) + bias)
    initial_cost = binary_cross_entropy(
        y_true, initial_predictions, house
    )

    print(f"Initial cost: {initial_cost:.4f}")

    # Train the model
    weights, bias = gradient_descent(
        X,
        y_true,
        house,
        weights,
        bias,
        learning_rate,
        iterations
    )

    # Final predictions and cost
    final_predictions = sigmoid(np.dot(X, weights) + bias)
    final_cost = binary_cross_entropy(
        y_true, final_predictions, house
    )

    print(f"Final cost: {final_cost:.4f}")
    print(f"Weights: {weights}")
    print(f"Bias: {bias:.4f}")

    # Display predictions
    print("\nPredictions:")
    for i, prediction in enumerate(final_predictions):
        print(
            f"Student {i + 1}: "
            f"{prediction:.4f} - "
            f"{'Gryffindor' if prediction >= 0.5 else 'Not Gryffindor'}"
        )
