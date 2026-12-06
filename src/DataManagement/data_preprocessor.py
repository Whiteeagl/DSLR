import numpy as np

from DataManagement.clean import Clean
from DataManagement.stats import Stats, ALL_COLUMNS
from DataManagement.normalize import Normalize
from macro import HOUSE_COL_KEY


class DataPreprocessor:

    def __init__(self, data: Stats | None = None):

        if data is not None and not isinstance(data, Stats):
            raise TypeError("Data must be of <class: Stats> type")

        self.data = data
        self.cleaner = Clean()
        self.normalizer = Normalize()
        self.is_fitted = False
        self.labels = []


    def _check_data_validity(self, data) -> Stats:

        if data is None:
            if self.data is None:
                raise ValueError("No data provided.")
            return self.data

        if not isinstance(data, Stats):
            raise TypeError("Data must be of <class: Stats> type")

        return data


    def fit_transform(self, data: Stats | None = None) -> np.ndarray:
        """
        Permet de nettoyer les outliers, les NaN et normalise les données
        en retournant les labels et les features prêtes à l'utilisation.
        """
        
        data = self._check_data_validity(data)

        # Récupérer les labels, ici les maisons (en numpy)
        self.labels = data.data[HOUSE_COL_KEY].to_numpy()

        # Récupérer les features
        # 1. Clean : Stats -> pd.DataFrame propre (sans NaN ni outliers)
        t_clean = self.cleaner.fit(data=data).transform(data=data)

        # 2. Normalize : Stats(t_clean) (par colonne) -> np.ndarray normalisé
        stats_clean = Stats(t_clean)
        t_normalize = self.normalizer.fit(data=stats_clean).transform(data=t_clean)

        self.is_fitted = True
        
        
        return {
            "labels": self.labels,
            "features": t_normalize,
            "feature_names": stats_clean.keys(),
            "means": np.array(list(stats_clean.mean(column=ALL_COLUMNS).values())),
            "stds": np.array(list(stats_clean.std(column=ALL_COLUMNS).values()))
        }


    def transform_reverse(self, data):
        """Annule la normalisation sur des données transformées."""

        if not self.is_fitted:
            raise ValueError("You must call fit_transform() before transform_reverse().")

        return self.normalizer.transform_reverse(data)
