import sys
from pandas import read_csv, errors, DataFrame
from numpy import zeros
from dataclasses import dataclass, field

from LogisticRegression.batch_gradient_descent import BatchGradientDescent
from LogisticRegression.stochastic_gradient_descent import StochasticGradientDescent
from LogisticRegression.mini_batch_gradient import MiniBatchGradientDescent

from DataManagement.data_preprocessor import DataPreprocessor as DP
from DataManagement.stats import Stats
from DataManagement.file_management import FileManagement
from macro import EXPORT_FILE, FEATURES

from rich.prompt import Prompt
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

@dataclass(kw_only=True)
class LogisticTrain:

    csv_file: str
    df_original: DataFrame = field(init=False, repr=False, compare=False)
    stats_data: Stats = field(init=False)
    cleaned_data: dict = field(init=False, default_factory=dict)
    models: dict = field(init=False, default_factory=dict)

    def __post_init__(self):

        try:
            # On extrait les données du CSV et on écarte la première colonne (index)
            self.df_original = read_csv(self.csv_file, index_col=0)

        except (FileNotFoundError, errors.EmptyDataError) as e:  # en cas d'erreur...
            raise ValueError(f"{self.csv_file} : {e}") from e

        self.stats_data = Stats(self.df_original)

    def _clean_file(self):

        # On initialise la classe DataPreprocessor pour le nettoyage
        _dp = DP(self.stats_data)
        self.cleaned_data = _dp.fit_transform()

        labels = self.cleaned_data["labels"]
        features = self.cleaned_data["features"]
        feature_names = self.cleaned_data["feature_names"]

        return labels, features, feature_names

    def train(
        self,
        algorithm="batch",
        learning_rate=0.1,
        iterations=3000,
        epochs=100,
        classes: list = None,
        save=False,
        save_file=EXPORT_FILE
    ):

        algorithm = algorithm.lower().strip()
        if algorithm not in ("batch", "stochastic", "mini-batch"):
            raise ValueError(
                "Algorithme inconnu. Choisir 'batch' ou 'stochastic'."
            )

        _l, _f, _f_n = self._clean_file()

        if not classes:
            classes = _f_n

        else:
            # 1. On associe chaque valeur à son index dans un dictionnaire
            index_map = {valeur: idx for idx, valeur in enumerate(_f_n)}

            # 2. On récupère l'index pour chaque élément de liste2
            resultat = [index_map[x] for x in classes]
            _f = _f[:, resultat]

            self.cleaned_data["means"] = self.cleaned_data["means"][resultat]
            self.cleaned_data["stds"] = self.cleaned_data["stds"][resultat]
            self.cleaned_data["fill_values"] = {
                col: self.cleaned_data["fill_values"][col]
                for col in classes
            }

            self.cleaned_data["bounds"] = {
                col: self.cleaned_data["bounds"][col]
                for col in classes
            }

            self.cleaned_data["columns"] = classes
        all_houses = sorted(set(_l))

        for house in all_houses:

            if algorithm == "batch":
                m = BatchGradientDescent(
                    X=_f,
                    y_true=_l,
                    house=house,
                    weights=zeros(_f.shape[1]),
                    bias=0.0,
                    learning_rate=learning_rate,
                    it=iterations
                )

                m.batch_gradient_descent()

            # FAIRE MINI BATCH
            elif algorithm == "mini-batch":
            
                m = MiniBatchGradientDescent(
                    X=_f,
                    y_true=_l,
                    house=house,
                    weights=zeros(_f.shape[1]),
                    bias=0.0,
                    learning_rate=learning_rate,
                    it=iterations,
                    batch_size=32
                )
                m.mini_batch_gradient_descent()
            
            else:

                m = StochasticGradientDescent(
                    X=_f,
                    y_true=_l,
                    house=house,
                    weights=zeros(_f.shape[1]),
                    bias=0.0,
                    learning_rate=learning_rate,
                    epochs=epochs
                )

                m.stochastic_gradient_descent()

            self.models[house] = m

        if save:
            self._save(save_file, features=classes)

    def _save(self, save_file, features=None):

        if not features:
            features = self.cleaned_data["feature_names"]

        FileManagement.export_model(
            filepath=save_file,
            models=self.models,
            means=self.cleaned_data["means"],
            stds=self.cleaned_data["stds"],
            fill_values=self.cleaned_data["fill_values"],
            bounds=self.cleaned_data["bounds"],
            #columns=self.cleaned_data["columns"],
            features=features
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


if __name__ == "__main__":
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
                iterations=3000,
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
