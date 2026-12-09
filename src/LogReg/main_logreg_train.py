import sys

from rich.prompt import Prompt
from rich.console import Console
from rich.panel import Panel

from LogisticRegression.main_gradient import display_training_summary
from LogReg.logreg_train import LogisticTrain
from macro import EXPORT_FILE, FEATURES


def main():
    console = Console()

    # 1. Vérification des arguments en ligne de commande
    if len(sys.argv) != 2:
        console.print(
            Panel(
                "[bold yellow]Usage :[/bold yellow] python logreg_train.py <dataset_train.csv>",
                title="[bold red]Argument manquant ou invalide[/bold red]",
                border_style="red",
                expand=False,
            )
        )
        sys.exit(1)

    csv_file = sys.argv[1]

    # 2. Choix de l'algorithme
    console.print(
        Panel(
            "[bold cyan]Choisissez votre algorithme d'entraînement[/bold cyan]\n\n"
            "[1] Batch Gradient Descent (BGD)\n"
            "[2] Stochastic Gradient Descent (SGD)\n"
            "[3] Mini-Batch Gradient Descent (M-BGD)",
            title="Training configuration",
            border_style="cyan",
            expand=False,
        )
    )

    try:
        choice = Prompt.ask(
            "[bold green]Votre choix[/bold green]",
            choices=["1", "2", "3"],
            default="1",
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Entraînement annulé par l'utilisateur.[/yellow]")
        sys.exit(0)

    algorithms = {
        "1": "batch",
        "2": "stochastic",
        "3": "mini-batch",
    }
    algorithm = algorithms[choice]

    # 3. Chargement, entraînement et affichage des résultats
    try:

        with console.status(
            f"[bold cyan]Chargement et entraînement ({algorithm}) sur '{csv_file}'...[/bold cyan]",
            spinner="dots",
        ):
            trainer = LogisticTrain(csv_file=csv_file)
            trainer.train(
                learning_rate=0.1,
                algorithm=algorithm,
                iterations=5000,
                epochs=100,
                classes=FEATURES,
                save=True,
            )

        # Affichage hors du bloc 'status' pour ne pas gêner le spinner
        console.print("\n[bold yellow]TRAINING COMPARISON[/bold yellow]\n")
        display_training_summary(trainer.models, algorithm)

        console.print(
            Panel(
                "[bold green]Entraînement terminé et paramètres sauvegardés avec succès ![/bold green]",
                border_style="green",
                expand=False,
            )
        )

    except (FileNotFoundError, ValueError) as e:
        console.print(f"[bold red]Erreur de données :[/bold red] {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Entraînement interrompu.[/yellow]")
        sys.exit(0)
    except Exception as e:
        console.print(f"[bold red]Erreur inattendue :[/bold red] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()