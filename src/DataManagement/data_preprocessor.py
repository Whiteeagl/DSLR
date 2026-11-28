import pandas as pd
import numpy as np

from DataManagement.clean import Clean
from DataManagement.stats import Stats
from DataManagement.normalize import Normalize


class DataPreprocessor:

    def __init__(self, data: Stats | None = None):

        if data is not None and not isinstance(data, Stats):
            raise TypeError("Data must be of <class: Stats> type")

        self.data = data
        self.cleaner = Clean()
        self.normalizer = Normalize()
        self.is_fitted = False

    
    def _check_data_validity(self, data) -> Stats:
        
        if data is None:
            if self.data is None:
                raise ValueError("No data provided.")
            return self.data

        if not isinstance(data, Stats):
            raise TypeError("Data must be of <class: Stats> type")

        return data


    """ def fit_transform(self, data: Stats | None = None):
        #Fit et applique Clean puis Normalize sur les données.
        
        data = self._check_data_validity(data)

        # 1. Nettoyage (outliers + NaN)
        t_clean = self.cleaner.fit(data=data).transform(data=data)

        # 2. Normalisation
        stats_clean = Stats(t_clean).stack()
        t_normalize = self.normalizer.fit(data=stats_clean).transform(data=t_clean)

        self.is_fitted = True
        return t_normalize """


    def fit_transform(self, data: Stats | None = None) -> np.ndarray:
        data = self._check_data_validity(data)

        # 1. Clean : Stats -> pd.DataFrame propre (sans NaN ni outliers)
        t_clean = self.cleaner.fit(data=data).transform(data=data)

        # 2. Normalize : Stats(t_clean) (par colonne) -> np.ndarray normalisé
        stats_clean = Stats(t_clean)
        t_normalize = self.normalizer.fit(data=stats_clean).transform(data=t_clean)

        self.is_fitted = True
        return t_normalize



    def transform_reverse(self, data):
        """Annule la normalisation sur des données transformées."""

        if not self.is_fitted:
            raise ValueError("You must call fit_transform() before transform_reverse().")

        return self.normalizer.transform_reverse(data)


import sys
if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise ValueError(f"{sys.argv[0]} : need .csv")

    raw_df = pd.read_csv(sys.argv[1], index_col="Index")
    stats_df = Stats(data=raw_df)
    test = DataPreprocessor(data=stats_df).fit_transform()
    print(test)
