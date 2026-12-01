import numpy as np
from LogisticRegression.maths import calculate_z, sigmoid, binary_cross_entropy, external_mean

# Difference entre le calcul du gradient et la descente de gradients
# Calcul du gradient: calcule la direction et le cout pour modifier les parametres du modele
# Descente de gradient: utilise le gradient pour mettre a jour les parametres du modele et reduire le cout


# Calcul de la descente de gradient
# Cost_history : liste des couts pour chaque iteration (a enlever si on est hors test)
# Learning rate: taux d'apprentissage / pas a ajuster pour gerer la vitesse de convergence
def gradient_descent(X, y_true, house, weights, bias, learning_rate, it):
    total = len(y_true)
    y_binary = (y_true == house).astype(int)
    cost_history = []

    for _ in range(it):
        z = calculate_z(X, weights, bias)
        y_pred = sigmoid(z)

        log_loss = binary_cross_entropy(y_true, y_pred, house)
        cost_history.append(log_loss)

        errors = y_pred - y_binary

        # Weights gradient
        gw = np.dot(X.T, errors) / total

        # Bias gradient
        gb = external_mean(errors, total)

        # Mise a jour des poids et du bias
        weights -= learning_rate * gw
        bias -= learning_rate * gb

    return weights, bias, cost_history


# Fonction d'affichage du tableau d'evolution du cout pour chaque maison
def print_cost_table(all_costs: dict[str, list[float]]) -> None:
    """Affiche 5 moments cles de l'evolution du cout pour chaque maison."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    BORDER = "\033[38;2;110;118;129m"

    HOUSE_COLORS = {
        "Gryffindor": "\033[38;2;235;65;65m",
        "Hufflepuff": "\033[38;2;255;200;40m",
        "Ravenclaw": "\033[38;2;65;125;230m",
        "Slytherin": "\033[38;2;70;175;90m",
    }

    rank_w = 12
    cost_w = 14
    bar_w = 20

    sep = f"{BORDER}│{RESET}"

    top = (
        f"{BORDER}╭{'─' * (rank_w + 2)}"
        f"┬{'─' * (cost_w + 2)}"
        f"┬{'─' * (bar_w + 2)}╮{RESET}"
    )

    middle = (
        f"{BORDER}├{'─' * (rank_w + 2)}"
        f"┼{'─' * (cost_w + 2)}"
        f"┼{'─' * (bar_w + 2)}┤{RESET}"
    )

    bottom = (
        f"{BORDER}╰{'─' * (rank_w + 2)}"
        f"┴{'─' * (cost_w + 2)}"
        f"┴{'─' * (bar_w + 2)}╯{RESET}"
    )

    # Les 5 moments cles de l'entrainement
    milestones = [
        (0.00, "Debut"),
        (0.33, "1/3"),
        (0.50, "Moitie"),
        (0.75, "3/4"),
        (1.00, "Fin"),
    ]

    for house, costs in all_costs.items():

        color = HOUSE_COLORS[house]
        total_iterations = len(costs)

        # Recuperation des indices correspondants
        selected = {}

        for ratio, label in milestones:
            index = round(ratio * (total_iterations - 1))
            selected[index] = label

        initial_cost = costs[0]
        final_cost = costs[-1]

        print(f"\n{color}{BOLD}🏰 {house.upper()}{RESET}")
        print(
            f"{DIM}   Initial cost : {initial_cost:.6f} | "
            f"Final cost : {final_cost:.6f} | "
            f"Iterations : {total_iterations}{RESET}\n"
        )

        print(top)

        print(
            f"{sep} {BOLD}{'Moment':<{rank_w}}{RESET} "
            f"{sep} {BOLD}{'Cost':>{cost_w}}{RESET} "
            f"{sep} {BOLD}{'Evolution':<{bar_w}}{RESET} {sep}"
        )

        print(middle)

        max_cost = max(costs)
        min_cost = min(costs)

        for index, label in selected.items():

            cost = costs[index]

            # Evolution du cout entre le debut et la fin
            if max_cost == min_cost:
                ratio = 1.0
            else:
                ratio = (max_cost - cost) / (max_cost - min_cost)

            filled = round(ratio * bar_w)
            bar = "█" * filled + "░" * (bar_w - filled)

            print(
                f"{sep} {label:<{rank_w}} "
                f"{sep} {color}{cost:>{cost_w}.6f}{RESET} "
                f"{sep} {color}{bar}{RESET} {sep}"
            )

        print(bottom)

        improvement = (
            (initial_cost - final_cost) / initial_cost * 100
            if initial_cost != 0 else 0
        )

        print(
            f"\n{color}{BOLD}✓ Amelioration : "
            f"{improvement:.2f}%{RESET}"
        )

