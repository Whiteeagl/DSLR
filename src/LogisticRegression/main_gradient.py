
import numpy as np

from LogisticRegression.batch_gradient_descent import BatchGradientDescent

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

console = Console()


def display_header():
    console.print(
        Panel(
            "[bold cyan]BATCH GRADIENT DESCENT[/bold cyan]\n"
            "[white]One-vs-Rest Training[/white]\n"
            "[dim]Harry Potter Houses Classification[/dim]",
            border_style="cyan",
            padding=(1, 2)
        )
    )


def display_training_summary(all_models, algorithm="batch"):

    console = Console()

    table = Table(
        title=f"{algorithm.upper()} - Training Summary",
        box=box.ROUNDED,
        border_style="cyan",
        header_style="bold cyan",
        show_lines=True
    )

    table.add_column("House", style="bold")
    table.add_column("Initial Cost", justify="right")
    table.add_column("Final Cost", justify="right")
    table.add_column("Improvement", justify="right")
    table.add_column("Steps", justify="right")
    table.add_column("Status", justify="center")

    for house, model in all_models.items():

        costs = model.cost_history

        if not costs:
            continue

        initial_cost = costs[0]
        final_cost = costs[-1]

        improvement = (
            (initial_cost - final_cost) / initial_cost * 100
            if initial_cost != 0 else 0
        )

        status = (
            "[green]IMPROVED[/green]"
            if final_cost < initial_cost
            else "[yellow]CHECK[/yellow]"
        )

        # Nombre d'itérations ou d'époques selon l'algorithme
        if algorithm == "batch":
            steps = model.it
            step_label = "Iterations"
        else:
            steps = model.epochs
            step_label = "Epochs"

        table.add_row(
            house,
            f"{initial_cost:.6f}",
            f"{final_cost:.6f}",
            f"[green]{improvement:.2f}%[/green]",
            str(steps),
            status
        )

    table.columns[4].header = step_label

    console.print(table)


def display_model_parameters(all_models):
    table = Table(
        title="Learned Model Parameters",
        box=box.ROUNDED,
        border_style="magenta",
        header_style="bold magenta",
        show_lines=True
    )

    table.add_column("House", style="bold")
    table.add_column("Weight 1", justify="right")
    table.add_column("Weight 2", justify="right")
    table.add_column("Weight 3", justify="right")
    table.add_column("Weight 4", justify="right")
    table.add_column("Bias", justify="right")

    for house, model in all_models.items():

        table.add_row(
            house,
            *[f"{weight:.5f}" for weight in model.weights],
            f"{model.bias:.5f}"
        )

    console.print(table)


def main():

    display_header()

    # --------------------------------------------------
    # DATASET FICTIF
    # --------------------------------------------------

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
    iterations = 15000

    all_models = {}

    # --------------------------------------------------
    # TRAINING - ONE-VS-REST
    # --------------------------------------------------

    console.print("\n[bold yellow]1. MODEL TRAINING[/bold yellow]\n")

    for house in houses:

        console.print(
            f"[bold cyan]Training {house}...[/bold cyan]"
        )

        model = BatchGradientDescent(
            X=X,
            y_true=y_true,
            house=house,
            weights=np.zeros(X.shape[1]),
            bias=0.0,
            learning_rate=learning_rate,
            it=iterations
        )

        with console.status(
            f"[yellow]Optimizing {house}...[/yellow]"
        ):
            model.batch_gradient_descent()

        all_models[house] = model

        console.print(
            f"[green]✓ {house} training completed[/green]"
        )

    # --------------------------------------------------
    # TRAINING SUMMARY
    # --------------------------------------------------

    console.print("\n[bold yellow]2. TRAINING COMPARISON[/bold yellow]\n")

    display_training_summary(all_models)

    # --------------------------------------------------
    # COST EVOLUTION
    # --------------------------------------------------

    console.print("\n[bold yellow]3. COST EVOLUTION[/bold yellow]")

    for model in all_models.values():
        model.print_cost_table()

    # --------------------------------------------------
    # MODEL PARAMETERS
    # --------------------------------------------------

    console.print("\n[bold yellow]4. LEARNED PARAMETERS[/bold yellow]\n")

    display_model_parameters(all_models)

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    console.print(
        Panel(
            "[bold green]ALL FOUR MODELS HAVE BEEN TRAINED[/bold green]\n"
            "[white]One-vs-Rest training completed successfully.[/white]",
            border_style="green",
            padding=(1, 2)
        )
    )


if __name__ == "__main__":
    main()
