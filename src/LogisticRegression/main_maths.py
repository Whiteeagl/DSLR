
import numpy as np

from LogisticRegression.maths import Maths

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box


console = Console()


def display_title():
    console.print(
        Panel(
            "[bold cyan]LOGISTIC REGRESSION[/bold cyan]\n"
            "[white]Mathematical Analysis & Statistics[/white]\n"
            "[dim]Harry Potter Houses Classification[/dim]",
            border_style="cyan",
            padding=(1, 2),
            expand=True
        )
    )


def display_table(title, columns, rows):
    table = Table(
        title=title,
        box=box.ROUNDED,
        border_style="cyan",
        header_style="bold cyan",
        show_lines=True
    )

    for column in columns:
        table.add_column(column, justify="center")

    for row in rows:
        table.add_row(*[str(value) for value in row])

    console.print(table)


def main():

    # --------------------------------------------------
    # DATASET FICTIF
    # --------------------------------------------------

    X = np.array([
        [0.80, 0.75, 0.70, 0.85],
        [0.90, 0.85, 0.80, 0.90],
        [0.75, 0.80, 0.65, 0.70],
        [0.85, 0.90, 0.75, 0.80],
        [0.30, 0.40, 0.35, 0.45]
    ])

    students = [
        "Student 1",
        "Student 2",
        "Student 3",
        "Student 4",
        "Student 5"
    ]

    features = [
        "Astronomy",
        "Herbology",
        "Charms",
        "Defense"
    ]

    y_true = np.array([
        "Gryffindor",
        "Gryffindor",
        "Gryffindor",
        "Gryffindor",
        "Slytherin"
    ])

    weights = np.array([2.0, 1.5, 1.0, 2.5])
    bias = -3.0

    houses = np.unique(y_true)

    # --------------------------------------------------
    # 1. STATISTIQUES DES FEATURES
    # --------------------------------------------------

    console.print("\n[bold yellow]1. FEATURE STATISTICS[/bold yellow]")

    feature_rows = []

    for i, feature in enumerate(features):
        values = X[:, i]

        feature_rows.append([
            feature,
            f"{Maths.external_mean(values):.3f}",
            f"{np.min(values):.3f}",
            f"{np.max(values):.3f}",
            f"{np.std(values):.3f}"
        ])

    display_table(
        "Feature Analysis",
        ["Feature", "Mean", "Min", "Max", "Std"],
        feature_rows
    )

    # --------------------------------------------------
    # 2. COMPARAISON DES MAISONS
    # --------------------------------------------------

    console.print("\n[bold yellow]2. HOUSE COMPARISON[/bold yellow]")

    house_rows = []

    for house in houses:
        mask = y_true == house
        house_data = X[mask]

        house_rows.append([
            house,
            int(np.sum(mask)),
            f"{np.mean(house_data):.3f}",
            f"{np.mean(house_data, axis=0)[0]:.3f}",
            f"{np.mean(house_data, axis=0)[1]:.3f}",
            f"{np.mean(house_data, axis=0)[2]:.3f}",
            f"{np.mean(house_data, axis=0)[3]:.3f}"
        ])

    display_table(
        "Average Grades by House",
        ["House", "Students", "Global Mean",
         "Astronomy", "Herbology", "Charms", "Defense"],
        house_rows
    )

    # --------------------------------------------------
    # 3. CALCULATE Z
    # --------------------------------------------------

    console.print("\n[bold yellow]3. LOGISTIC REGRESSION - Z SCORES[/bold yellow]")

    z = Maths.calculate_z(X, weights, bias)

    z_rows = []

    for student, score in zip(students, z):
        z_rows.append([
            student,
            f"{score:.4f}"
        ])

    display_table(
        "Linear Scores (Z)",
        ["Student", "Z Score"],
        z_rows
    )

    # --------------------------------------------------
    # 4. SIGMOID
    # --------------------------------------------------

    console.print("\n[bold yellow]4. SIGMOID - PREDICTED PROBABILITIES[/bold yellow]")

    predictions = Maths.sigmoid(z)

    prediction_rows = []

    for student, house, probability in zip(
        students, y_true, predictions
    ):
        prediction_rows.append([
            student,
            house,
            f"{probability:.2%}",
            "[green]Positive[/green]" if probability >= 0.5
            else "[red]Negative[/red]"
        ])

    display_table(
        "Gryffindor Probability",
        ["Student", "Real House", "Probability", "Binary Prediction"],
        prediction_rows
    )

    # --------------------------------------------------
    # 5. BINARY CROSS ENTROPY PAR MAISON
    # --------------------------------------------------

    console.print("\n[bold yellow]5. BINARY CROSS ENTROPY[/bold yellow]")

    bce_rows = []

    for house in houses:
        cost = Maths.binary_cross_entropy(
            y_true,
            predictions,
            house
        )

        bce_rows.append([
            house,
            f"{cost:.6f}"
        ])

    display_table(
        "Cost Comparison by House",
        ["House", "Binary Cross Entropy"],
        bce_rows
    )

    # --------------------------------------------------
    # 6. FINAL SUMMARY
    # --------------------------------------------------

    console.print("\n[bold yellow]6. FINAL SUMMARY[/bold yellow]")

    average_probability = Maths.external_mean(predictions)

    predicted_count = np.sum(predictions >= 0.5)
    actual_count = np.sum(y_true == houses[0])

    summary = Table(
        box=box.DOUBLE,
        border_style="green",
        show_header=False
    )

    summary.add_column("Statistic", style="bold white")
    summary.add_column("Value", justify="right", style="cyan")

    summary.add_row("Number of students", str(len(X)))
    summary.add_row("Number of features", str(X.shape[1]))
    summary.add_row("Number of houses", str(len(houses)))
    summary.add_row("Mean predicted probability", f"{average_probability:.2%}")
    summary.add_row("Actual Gryffindor students", str(actual_count))
    summary.add_row("Predicted Gryffindor students", str(predicted_count))

    console.print(summary)

    console.print(
        Panel(
            "[bold green]STATISTICAL ANALYSIS COMPLETED[/bold green]",
            border_style="green"
        )
    )


if __name__ == "__main__":
    main()
