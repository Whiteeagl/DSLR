import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box


class DisplayClass:
    """
    Class to handle the display of predictions and statistics.
    """

    console = Console()

    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities)

        self.houses = np.array([
            "Gryffindor",
            "Hufflepuff",
            "Ravenclaw",
            "Slytherin"
        ])

        self.predicted_houses = self.houses[
            np.argmax(probabilities, axis=1)
        ]

    def display_house_statistics(self):
        """
        Display statistics about the predicted houses.
        """
        table = Table(
            title="Répartition des maisons prédites",
            box=box.ROUNDED,
            show_lines=True
        )

        table.add_column("Maison", style="bold")
        table.add_column("Élèves", justify="right")
        table.add_column("Répartition", justify="right")
        table.add_column("Probabilité moyenne", justify="right")

        total = len(self.predicted_houses)

        house_colors = {
            "Gryffindor": "red",
            "Hufflepuff": "yellow",
            "Ravenclaw": "blue",
            "Slytherin": "green"
        }

        for i, house in enumerate(self.houses):

            count = np.sum(self.predicted_houses == house)
            percentage = count / total * 100 if total else 0
            mean_probability = np.mean(self.probabilities[:, i]) * 100

            color = house_colors.get(house, "white")

            table.add_row(
                f"[{color}]{house}[/{color}]",
                str(count),
                f"{percentage:.1f} %",
                f"{mean_probability:.1f} %"
            )

        self.console.print()
        self.console.print(table)

    def display_predictions(self, indices):
        """
        Display individual predictions with probabilities.
        """

        table = Table(
            title="Prédictions individuelles",
            box=box.ROUNDED,
            show_lines=True
        )

        table.add_column("Index", justify="center", style="dim")

        for house in self.houses:
            table.add_column(house, justify="right")

        table.add_column("Maison prédite", style="bold")

        house_colors = {
            "Gryffindor": "red",
            "Hufflepuff": "yellow",
            "Ravenclaw": "blue",
            "Slytherin": "green"
        }

        for i, index in enumerate(indices):

            row = [str(index)]

            for probability in self.probabilities[i]:
                row.append(f"{probability * 100:.1f} %")

            predicted = self.predicted_houses[i]
            color = house_colors.get(predicted, "white")

            row.append(f"[{color}]{predicted}[/{color}]")

            table.add_row(*row)

        self.console.print()
        self.console.print(table)

    def display_export_success(self, path, total):
        """
        Display a success message after generating the CSV file.
        """
        self.console.print()
        self.console.print(Panel(
            f"[bold green]Fichier généré avec succès ![/bold green]\n\n"
            f"Fichier : [cyan]{path}[/cyan]\n"
            f"Nombre de prédictions : [bold]{total}[/bold]",
            title="Export CSV",
            border_style="green"
        ))
