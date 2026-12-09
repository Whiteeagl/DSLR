import numpy as np
from rich.console import Console
from rich.table import Table
from rich import box

from LogisticRegression.maths import Maths
from .batch_gradient_descent import BatchGradientDescent

class MiniBatchGradientDescent:

    def __init__(
        self,
        X,
        y_true,
        house,
        weights,
        bias,
        learning_rate,
        it,
        batch_size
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
        self.epochs = it
        self.batch_size = batch_size

        # Historique des couts
        self.cost_history = []



    def mini_batch_gradient_descent(self):

        for idx in range(self.epochs):
            # 1. On génère les index de 0 à N-1 dans un ordre aléatoire
            indices = np.random.permutation(len(self.X))

            # 2. On applique ce même ordre aux deux tableaux (Fancy Indexing)
            f_shuffled = self.X[indices]
            l_shuffled = self.y_true[indices]

            for i in range(0, len(f_shuffled), self.batch_size):
                X_batch = f_shuffled[i : i + self.batch_size]
                y_batch = l_shuffled[i : i + self.batch_size]

                batch = BatchGradientDescent(
                    X= X_batch,
                    y_true= y_batch,
                    house= self.house,
                    weights= self.weights,
                    bias= self.bias,
                    learning_rate= self.learning_rate,
                    it= 1
                )
                self.weights, self.bias, batch_cost = batch.batch_gradient_descent()
                self.cost_history.extend(batch_cost)

        return self.weights, self.bias, self.cost_history


    def print_cost_table(self):
        """
        Affichage epure de l'evolution du cout pour le Mini-Batch Gradient Descent.
        """
        console = Console()

        if not self.cost_history:
            console.print("[bold yellow]⚠ Aucun entrainement effectue.[/bold yellow]")
            return

        # Calcul des infos de structure du Mini-Batch
        total_updates = len(self.cost_history)
        batches_per_epoch = max(1, total_updates // self.it)

        table = Table(
            title=f"[bold white]Mini-Batch Gradient Descent[/bold white] • [bold cyan]{self.house}[/bold cyan]",
            caption=f"[dim]Epochs: {self.it} | Batch size: {self.batch_size} | LR: {self.learning_rate} | Mises a jour totales: {total_updates}[/dim]",
            box=box.SIMPLE_HEAVY,
            header_style="bold magenta",
            border_style="bright_black",
            padding=(0, 2)
        )

        table.add_column("Étape", style="bold cyan", justify="left")
        table.add_column("Epoch", justify="center", style="dim")
        table.add_column("Step (Batch)", justify="center")
        table.add_column("Cost", justify="right", style="bold white")
        table.add_column("Convergence", justify="left")

        milestones = [
            (0.00, "Début"),
            (0.25, "25 %"),
            (0.50, "50 %"),
            (0.75, "75 %"),
            (1.00, "Fin")
        ]

        # Dédoublonnage des index si total_updates est très petit
        selected = {}
        for ratio, label in milestones:
            idx = round(ratio * (total_updates - 1))
            selected[idx] = label

        initial_cost = self.cost_history[0]
        final_cost = self.cost_history[-1]
        max_cost = max(self.cost_history)
        min_cost = min(self.cost_history)

        for idx, label in selected.items():
            cost = self.cost_history[idx]
            current_epoch = (idx // batches_per_epoch) + 1

            # Ratio de progression (0.0 = pire coût, 1.0 = meilleur coût)
            if max_cost == min_cost:
                progress = 1.0
            else:
                progress = (max_cost - cost) / (max_cost - min_cost)

            # Couleur dynamique de la barre selon la progression
            bar_color = "red" if progress < 0.33 else "yellow" if progress < 0.75 else "green"
            filled = round(progress * 16)
            bar = f"[{bar_color}]{'━' * filled}[/{bar_color}][dim]{'─' * (16 - filled)}[/dim]"

            table.add_row(
                label,
                f"{current_epoch}/{self.it}",
                f"#{idx + 1}",
                f"{cost:.6f}",
                bar
            )

        improvement = ((initial_cost - final_cost) / initial_cost * 100) if initial_cost != 0 else 0

        console.print()
        console.print(table)

        # Résumé final dans un petit encadré sobre
        summary = Text.assemble(
            ("Coût initial : ", "dim"), (f"{initial_cost:.4f}   ", "white"),
            ("Coût final : ", "dim"), (f"{final_cost:.4f}   ", "bold white"),
            ("Gain : ", "dim"), (f"+{improvement:.2f}%", "bold green" if improvement > 0 else "bold red")
        )
        console.print(Panel(summary, box=box.ROUNDED, border_style="green", expand=False))
