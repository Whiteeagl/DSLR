import numpy as np
from rich.console import Console
from rich.table import Table
from rich import box
from LogisticRegression.maths import Maths


# Le Stochastic Gradient Descent fait une mise a jour apres chaque observation.
# Il est plus rapide mais moins stable que le Batch Gradient Descent.
class StochasticGradientDescent:
    """
    Classe pour la descente de gradient stochastique et son affichage.
    """
    def __init__(
        self,
        X,
        y_true,
        house,
        weights,
        bias,
        learning_rate,
        epochs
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
        self.epochs = epochs

        # Historique des couts
        self.cost_history = []

    def stochastic_gradient_descent(self):
        """
        Calcul de la descente de gradient stochastique.
        Une mise a jour par observation, donc M (total des observations) mises a jour par epoch.
        """

        total = len(self.y_true)
        self.cost_history = []

        # Coût initial AVANT entraînement
        z_all = Maths.calculate_z(
            self.X,
            self.weights,
            self.bias
        )

        y_all_pred = Maths.sigmoid(z_all)

        initial_cost = Maths.binary_cross_entropy(
            self.y_true,
            y_all_pred,
            self.house
        )

        self.cost_history.append(initial_cost)

        for _ in range(self.epochs):

            # Mélanger les observations à chaque epoch
            indices = np.random.permutation(total)

            for i in indices:

                # Une seule observation
                xi = self.X[i]
                yi = int(self.y_true[i] == self.house)

                z = Maths.calculate_z(self.X[i:i+1], self.weights, self.bias)
                y_pred = Maths.sigmoid(z)
                prediction = float(np.asarray(y_pred).squeeze())

                # Gradient pour cette observation
                dw = xi * (prediction - yi)
                db = prediction - yi

                # Mise a jour des parametres du modele
                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db

            # Calcul du cout apres chaque epoch (all datas)
            z_all = Maths.calculate_z(self.X, self.weights, self.bias)
            y_all_pred = Maths.sigmoid(z_all)

            log_loss = Maths.binary_cross_entropy(self.y_true, y_all_pred, self.house)
            self.cost_history.append(log_loss)

        return self.weights, self.bias, self.cost_history

    def print_cost_table(self):
        """
        Affichage de l'evolution du cout par epoch.
        """

        console = Console()

        table = Table(
            title=f"Stochastic Gradient Descent - {self.house}",
            box=box.ROUNDED,
            border_style="green"
        )

        table.add_column("Moment", style="bold green")
        table.add_column("Epoch", justify="center")
        table.add_column("Cost", justify="right")
        table.add_column("Variation", justify="right")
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

        total_epochs = len(self.cost_history)

        selected = {}

        for ratio, label in milestones:
            index = round(ratio * (total_epochs - 1))
            selected[index] = label

        initial_cost = self.cost_history[0]
        final_cost = self.cost_history[-1]

        min_cost = min(self.cost_history)
        max_cost = max(self.cost_history)

        for index, label in selected.items():

            cost = self.cost_history[index]

            # Variation par rapport a l'epoch precedente
            if index == 0:
                variation = "-"
                trend = "[cyan]Depart[/cyan]"

            else:
                previous_cost = self.cost_history[index - 1]
                difference = cost - previous_cost

                if difference < 0:
                    variation = f"[green]{difference:.6f}[/green]"
                    trend = "[green]↓ Baisse[/green]"

                elif difference > 0:
                    variation = f"[red]+{difference:.6f}[/red]"
                    trend = "[red]↑ Hausse[/red]"

                else:
                    variation = "0.000000"
                    trend = "[yellow]= Stable[/yellow]"

            # Barre de progression du cout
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
                variation,
                bar + " " + trend
            )

        # Amelioration globale
        improvement = (
            (initial_cost - final_cost) / initial_cost * 100
            if initial_cost != 0 else 0
        )

        best_epoch = np.argmin(self.cost_history) + 1

        console.print(table)

        console.print(
            f"[bold green]Amelioration globale : "
            f"{improvement:.2f}%[/bold green]"
        )

        console.print(
            f"[bold cyan]Meilleur cout : "
            f"{min_cost:.6f} (epoch {best_epoch})[/bold cyan]"
        )

        console.print(
            f"[bold yellow]Nombre de mises a jour : "
            f"{total_epochs * len(self.y_true)}[/bold yellow]"
        )
