from pandas import read_csv, errors, DataFrame
from numpy import zeros
from dataclasses import dataclass, field

from rich.console import Console
from LogisticRegression.batch_gradient_descent import BatchGradientDescent
from DataManagement.data_preprocessor import DataPreprocessor as DP
from DataManagement.stats import Stats
from LogisticRegression.main_gradient import display_training_summary
from Model.file_management import FileManagement
from macro import EXPORT_FILE

# 1 [x] Accepter dataset_train.csv en arg 
# 2 [x] Utiliser les modules de préparation et d'entraînement
# 3 [x] Sauvegarder les poids de tous les modèles
# 4 [x] Sauvegarder les paramètres de normalisation et les informations nécessaire à la prédiction
#
#   [x] Livrable : un progr. d entraînement exécutable depuis le terminal
#            générant un fichier de modèles.

console = Console()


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

        return labels, features

    def train(self, learning_rate=0.1, iterations=3000, save=False):

        _l, _f = self._clean_file()
        all_houses = sorted(set(_l))

        for house in all_houses:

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
            self.models[house] = m

            console.print("\n[bold yellow]2. TRAINING COMPARISON[/bold yellow]\n")
            display_training_summary(self.models)

        if save:
            self._save()

    def _save(self):

        FileManagement.export_model(
            filepath=EXPORT_FILE,
            models=self.models,
            means=self.cleaned_data["means"],
            stds=self.cleaned_data["stds"],
            features=self.cleaned_data["feature_names"]
        )
