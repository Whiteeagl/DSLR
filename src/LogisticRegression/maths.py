import numpy as np


class Maths:

    @staticmethod
    def external_mean(values):
        """
        Calcul de la moyenne externe d'une liste de valeurs.
        """
        return sum(values) / len(values)

    @staticmethod
    def external_sum(values):
        """
        Calcul de la somme d'un set de donnees
        """
        total = 0
        for x in values:
            total += x
        return total

    @staticmethod
    def calculate_z(X: np.ndarray, weights: np.ndarray, bias: float) -> float:
        """
        Calcul de Z, le score d'un élève après avoir récupéré ses notes et les poids des features concernées.
        Le bias est un paramètre appris par le modèle qui sert à décaler le score global, indépendamment des notes de l'élève.
        """
        return np.dot(X, weights) + bias

    @staticmethod
    def sigmoid(z: float) -> float:
        """
        Fonction Sigmoid -- Transforme mon resultat en une valeur comprise entre 0 et 1
        C'est la derniere etape de l'algorithme de regression logistique: la prediction
        """
        return 1 / (1 + np.exp(-z))

    @staticmethod
    def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray, house: str) -> float:
        """
        Calcul du cout (BCE) -- Compare les probabilites du modele aux veritables reponses du dataset d'entrainement
        Donne une marge d'erreurs (log loss)
        """
        epsilon = 1e-15  # pour eviter le log(0)
        y_binary = (y_true == house).astype(int)

        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

        values = y_binary * np.log(y_pred) + (1 - y_binary) * np.log(1 - y_pred)
        cost_homemade = - Maths.external_mean(values)

        return cost_homemade
