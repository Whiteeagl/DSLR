import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

from LogisticRegression.maths import Maths


# Le Batch Gradient Descent fait une mise a jour apres avoir etudie toutes les donnees.
# Il est precis et stable, mais peut vite etre couteux sur des grands jeux de donnees.
class BatchGradientDescent:
    """
    Difference entre le calcul du gradient et la descente de gradient
    Calcul du gradient: calcule la direction et le cout pour modifier les parametres du modele
    Descente de gradient: utilise le gradient pour mettre a jour les parametres du modele et reduire le cout
    """

    def __init__(
        self,
        X,
        y_true,
        house,
        weights,
        bias,
        learning_rate,
        it
    ):
        # Donnees
        self.X = X
        self.y_true = y_true
        self.house = house

        # Parametres du modele
        self.weights = weights.copy()
        self.bias = bias

        # Parametres d'entrainement
        self.learning_rate = learning_rate
        self.it = it

        # Historique des couts
        self.cost_history = []

    def batch_gradient_descent(self):
        """
        Calcul de la descente de gradient
        Cost_history : liste des couts pour chaque iteration (a enlever si on est hors test)
        Learning rate: taux d'apprentissage / pas a ajuster pour gerer la vitesse de convergence
        """

        total = len(self.y_true)
        y_binary = (self.y_true == self.house).astype(int)
        self.cost_history = []

        for _ in range(self.it):
            z = Maths.calculate_z(self.X, self.weights, self.bias)
            y_pred = Maths.sigmoid(z)

            log_loss = Maths.binary_cross_entropy(self.y_true, y_pred, self.house)
            self.cost_history.append(log_loss)

            if len(self.cost_history) > 1:
                improvement = abs(self.cost_history[-2] - self.cost_history[-1])

                if improvement < 1e-6:
                    print(f"Convergence atteinte apres {_ + 1} iterations.")
                    break

            errors = y_pred - y_binary

            # Weights gradient
            gw = np.dot(self.X.T, errors) / total

            # Bias gradient
            gb = Maths.external_mean(errors)

            # Mise a jour des poids et du bias
            self.weights -= self.learning_rate * gw
            self.bias -= self.learning_rate * gb

        return self.weights, self.bias, self.cost_history

    def print_cost_table(self):
        """
        Affichage de l'evolution du cout pour cette maison.
        """

        console = Console()

        table = Table(
            title=f"Batch Gradient Descent - {self.house}",
            box=box.ROUNDED,
            border_style="cyan"
        )

        table.add_column("Moment", style="bold cyan")
        table.add_column("Iteration", justify="center")
        table.add_column("Cost", justify="right")
        table.add_column("Evolution", justify="left")

        if not self.cost_history:
            console.print("[yellow]Aucun entrainement effectue.[/yellow]")
            return

        milestones = [
            (0.00, "Debut"),
            (0.33, "1/3"),
            (0.50, "Moitie"),
            (0.75, "3/4"),
            (1.00, "Fin")
        ]

        total_iterations = len(self.cost_history)

        selected = {}

        for ratio, label in milestones:
            index = round(ratio * (total_iterations - 1))
            selected[index] = label

        initial_cost = self.cost_history[0]
        final_cost = self.cost_history[-1]

        max_cost = max(self.cost_history)
        min_cost = min(self.cost_history)

        for index, label in selected.items():

            cost = self.cost_history[index]

            if max_cost == min_cost:
                ratio = 1.0
            else:
                ratio = (max_cost - cost) / (max_cost - min_cost)

            filled = round(ratio * 20)

            bar = "█" * filled + "░" * (20 - filled)

            table.add_row(
                label,
                str(index + 1),
                f"{cost:.6f}",
                bar
            )

        improvement = (
            (initial_cost - final_cost) / initial_cost * 100
            if initial_cost != 0 else 0
        )

        console.print(table)

        console.print(
            f"[bold green]Amelioration : {improvement:.2f}%[/bold green]"
        )
