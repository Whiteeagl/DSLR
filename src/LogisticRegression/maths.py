import numpy as np


# Fonction externe mean
def external_mean(values, total):
    return sum(values) / total


# Calcul de Z -- Score d'un eleve apres avoir recupere ses notes et les poids des features concernees
# Le bias est un parametre appris par le modele qui sert a decaler le score global, independement des notes de l'eleve
def calculate_z(X: np.ndarray, weights: np.ndarray, bias: float) -> float:
    return np.dot(X, weights) + bias


# Fonction Sigmoid -- Transforme mon resultat en une valeur comprise entre 0 et 1
# C'est la derniere etape de mon algorithme de regression logistique: la prediction
def sigmoid(z: float) -> float:
    return 1 / (1 + np.exp(-z))


# Calcul du cout (BCE) -- Compare les probabilites du modele aux veritables reponses du dataset d'entrainement
# Donne une marge d'erreurs (log loss)
def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray, house: str) -> float:
    epsilon = 1e-15  # pour eviter le log(0)
    y_binary = (y_true == house).astype(int)

    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    values = y_binary * np.log(y_pred) + (1 - y_binary) * np.log(1 - y_pred)
    cost_homemade = - external_mean(values, len(y_binary))

    return cost_homemade


if __name__ == "__main__":
    scores = np.array([10, 15, 13, 9, 3])
    weights = np.array([0, 0, 0, 0, 0])

    houses = np.array([
        "Gryffindor",
        "Slytherin",
        "Gryffindor",
        "Ravenclaw",
        "Hufflepuff"
    ])

    predict = np.array([0.9, 0.2, 0.8, 0.1, 0.3])

    z = calculate_z(scores, weights, bias=-0.5)
    sig = sigmoid(z)

    print(f"Prediction: {sig * 100}%")

    cost = binary_cross_entropy(houses, predict, "Gryffindor")
