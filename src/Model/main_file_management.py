
import os
import numpy as np

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from Model.file_management import FileManagement


console = Console()


def create_fake_model():
    """Create fake model parameters for testing."""

    features = [
        "Astronomy",
        "Herbology",
        "Charms",
        "Defense Against the Dark Arts"
    ]

    means = np.array([12.375, 12.625, 11.125, 12.0])
    stds = np.array([4.610, 4.344, 3.796, 4.031])

    # Clean parameters
    fill_values = {
        "Astronomy": 12.0,
        "Herbology": 13.0,
        "Charms": 11.0,
        "Defense Against the Dark Arts": 12.0
    }

    bounds = {
        "Astronomy": [2.0, 20.0],
        "Herbology": [3.0, 22.0],
        "Charms": [4.0, 19.0],
        "Defense Against the Dark Arts": [1.0, 21.0]
    }

    columns = features.copy()

    models = {
        "Gryffindor": {
            "weights": np.array([0.1, 0.2, 0.3, 0.4]),
            "bias": 0.5
        },
        "Hufflepuff": {
            "weights": np.array([0.2, 0.3, 0.1, 0.4]),
            "bias": 0.3
        },
        "Ravenclaw": {
            "weights": np.array([0.3, 0.1, 0.4, 0.2]),
            "bias": 0.2
        },
        "Slytherin": {
            "weights": np.array([0.4, 0.2, 0.3, 0.1]),
            "bias": 0.1
        }
    }

    return (
        features,
        means,
        stds,
        fill_values,
        bounds,
        columns,
        models
    )


def display_export_test(filepath):
    """Test model export."""

    console.print()
    console.rule("[bold cyan]TEST 1 - EXPORT MODEL[/bold cyan]")

    data = create_fake_model()

    features, means, stds, fill_values, bounds, columns, models = data

    try:
        FileManagement.export_model(
            filepath=filepath,
            models=models,
            means=means,
            stds=stds,
            fill_values=fill_values,
            bounds=bounds,
            columns=columns,
            features=features
        )

        if os.path.exists(filepath):
            console.print(
                Panel(
                    f"[bold green]Export réussi ![/bold green]\n"
                    f"Fichier créé : [cyan]{filepath}[/cyan]",
                    border_style="green",
                    title="Export"
                )
            )
            return True

    except (IOError, TypeError, ValueError) as error:
        console.print(f"[bold red]Erreur d'export : {error}[/bold red]")

    console.print("[bold red]Échec de l'export[/bold red]")
    return False


def display_import_test(filepath):
    """Test model import."""

    console.print()
    console.rule("[bold cyan]TEST 2 - IMPORT MODEL[/bold cyan]")

    try:
        imported_data = FileManagement.import_model(filepath)

        table = Table(
            title="Paramètres du modèle importé",
            box=box.ROUNDED,
            show_lines=True
        )

        table.add_column("Paramètre", style="cyan")
        table.add_column("Valeur", justify="right")

        table.add_row("Nombre de features", str(len(imported_data["features"])))
        table.add_row("Nombre de maisons", str(len(imported_data["models"])))
        table.add_row("Means", str(imported_data["means"]))
        table.add_row("Stds", str(imported_data["stds"]))
        table.add_row("Fill values", str(imported_data["fill_values"]))
        table.add_row("Bounds", str(imported_data["bounds"]))
        table.add_row("Columns", str(imported_data["features"]))

        console.print(table)

        weights_table = Table(
            title="Poids importés",
            box=box.ROUNDED
        )

        weights_table.add_column("Maison", style="bold")
        weights_table.add_column("Weights")
        weights_table.add_column("Bias")

        for house, model in imported_data["models"].items():
            weights_table.add_row(
                house,
                str(model["weights"]),
                str(model["bias"])
            )

        console.print(weights_table)

        console.print(
            Panel(
                "[bold green]Import réussi ![/bold green]",
                border_style="green"
            )
        )

        return imported_data

    except RuntimeError as error:
        console.print(f"[bold red]Erreur : {error}[/bold red]")
        return None


def display_comparison(original_data, imported_data):
    """Compare original and imported parameters."""

    console.print()
    console.rule("[bold cyan]TEST 3 - DATA COMPARISON[/bold cyan]")

    (
        original_features,
        original_means,
        original_stds,
        original_fill_values,
        original_bounds,
        original_columns,
        original_models
    ) = original_data

    models_match = all(
        np.allclose(
            original_models[house]["weights"],
            imported_data["models"][house]["weights"]
        )
        and np.isclose(
            original_models[house]["bias"],
            imported_data["models"][house]["bias"]
        )
        for house in original_models
    )

    checks = {
        "Features": original_features == imported_data["features"],
        "Means": np.allclose(original_means, imported_data["means"]),
        "Stds": np.allclose(original_stds, imported_data["stds"]),
        "Fill values": original_fill_values == imported_data["fill_values"],
        "Bounds": original_bounds == imported_data["bounds"],
        #"Columns": original_columns == imported_data["columns"],
        "Models": models_match
    }

    table = Table(
        title="Comparaison avant / après import",
        box=box.ROUNDED
    )

    table.add_column("Élément", style="cyan")
    table.add_column("Résultat", justify="center")

    for name, success in checks.items():
        result = (
            "[bold green]OK[/bold green]"
            if success else
            "[bold red]FAILED[/bold red]"
        )
        table.add_row(name, result)

    console.print(table)

    if all(checks.values()):
        console.print(
            Panel(
                "[bold green]Tous les tests sont réussis ![/bold green]\n"
                "Les données importées sont identiques aux données exportées.",
                border_style="green"
            )
        )
    else:
        console.print(
            Panel(
                "[bold red]Certains tests ont échoué ![/bold red]",
                border_style="red"
            )
        )


def main():

    filepath = "test_model_params.json"

    console.print(
        Panel(
            "[bold cyan]FILE MANAGEMENT TEST[/bold cyan]\n"
            "Testing JSON export and import",
            border_style="cyan"
        )
    )

    original_data = create_fake_model()

    # Test 1: Export
    export_success = display_export_test(filepath)

    if not export_success:
        return

    # Test 2: Import
    imported_data = display_import_test(filepath)

    if imported_data is None:
        return

    # Test 3: Compare original and imported data
    display_comparison(original_data, imported_data)

    console.print()
    console.print("[dim]Test terminé.[/dim]")


if __name__ == "__main__":
    main()
