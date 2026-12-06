import sys
from rich.console import Console
from rich.panel import Panel
from LoGreg.logreg_train import LogisticTrain


def main():
    console = Console()

    # 1. Vérification des arguments en ligne de commande
    if len(sys.argv) != 2:
        console.print(
            Panel(
                "[bold yellow]Usage :[/bold yellow] python logreg_train.py <dataset_train.csv>",
                title="[bold red]Argument manquant ou invalide[/bold red]",
                border_style="red",
                expand=False
            )
        )
        sys.exit(1)

    csv_file = sys.argv[1]

    try:
        # 2. Chargement et entraînement avec indicateur visuel
        with console.status(f"[bold cyan]Chargement et entraînement sur '{csv_file}'...[/bold cyan]", spinner="dots"):
            trainer = LogisticTrain(csv_file=csv_file)
            trainer.train(learning_rate=0.1, iterations=5000, save=True)

        # 3. Confirmation de succès
        console.print(
            Panel(
                "[bold green]Entraînement terminé et paramètres sauvegardés avec succès ![/bold green]",
                border_style="green",
                expand=False
            )
        )

    except ValueError as e:
        console.print(f"[bold red]Erreur de fichier :[/bold red] {e}")
        sys.exit(1)
    except Exception as e:
        console.print(f"[bold red]Erreur inattendue :[/bold red] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
