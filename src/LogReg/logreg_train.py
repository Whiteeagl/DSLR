from pandas import read_csv, errors, DataFrame
from numpy import zeros
from dataclasses import dataclass, field
from LogisticRegression.gradient_descent import GradientDescent
from DataManagement.data_preprocessor import DataPreprocessor as DP
from DataManagement.stats import Stats
from Model.file_management import FileManagement
from macro import EXPORT_FILE

import sys
from rich.console import Console
from rich.panel import Panel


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

    def train(self, learning_rate=0.1, iterations=3000, classes: list= None, save=False):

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

            m = GradientDescent(
                X=_f,
                y_true=_l,
                house=house,
                weights=zeros(_f.shape[1]),
                bias=0.0,
                learning_rate=learning_rate,
                it=iterations
            )

            m.gradient_descent()
            self.models[house] = m

        if save:
            print(classes)
            self._save(features=classes)

    def _save(self, features=None):

        if not features:
            features = self.cleaned_data["feature_names"]

        FileManagement.export_model(
            filepath=EXPORT_FILE,
            models=self.models,
            means=self.cleaned_data["means"],
            stds=self.cleaned_data["stds"],
            fill_values=self.cleaned_data["fill_values"],
            bounds=self.cleaned_data["bounds"],
            columns=self.cleaned_data["columns"],
            features=features
        )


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

            _c = ["Herbology", "Astronomy", "Charms", "Ancient Runes", "Defense Against the Dark Arts"]
            trainer.train(learning_rate=0.1, iterations=5000, classes=_c, save=True)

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
