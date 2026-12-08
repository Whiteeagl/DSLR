from __future__ import annotations
import pandas as pd

from DataManagement.data_transformer import DataTransformer
from DataManagement.stats import Stats


class Clean(DataTransformer):

    def __init__(self):
        self.fill_values = {}
        self.bounds = {}
        self.columns = None

    def _check_data_validity(self, data):

        if not isinstance(data, Stats):
            raise TypeError("Data must be from <class: Stats> type")
        return data

    def load_parameters(self, fill_values, bounds, columns):
        """
        Load cleaning parameters learned during training.
        """

        self.fill_values = fill_values
        self.bounds = bounds
        self.columns = columns

    def fit(self, data: Stats) -> "Clean":
        """Apprend les bornes d'outliers et les valeurs de remplacement par colonne."""

        data = self._check_data_validity(data=data)

        self.columns = data.num_data.columns.tolist()
        self.fill_values = {}
        self.bounds = {}

        for column in self.columns:

            # Médiane depuis la classe Stats du coup
            value = data.median(column=column)

            if pd.isna(value):
                raise ValueError(f"Cannot calculate a replacement for '{column}'.")
            self.fill_values[column] = value

            # Calcul des bornes IQR via Stats
            q1 = data.quantile(q=0.25, column=column)
            q3 = data.quantile(q=0.75, column=column)
            iqr = q3 - q1

            self.bounds[column] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)

        return self

    def transform(self, data: Stats) -> pd.DataFrame:
        """Remplace les outliers par NaN puis remplit tous les NaN."""

        data = self._check_data_validity(data=data)

        if self.columns is None:
            raise ValueError("You must call fit() before transform().")
        if data.num_data.columns.tolist() != self.columns:
            raise ValueError("The columns do not match the fitted dataset.")

        cleaned_data = data.num_data.copy()

        for column in self.columns:
            b1, b2 = self.bounds[column]
            fill_val = self.fill_values[column]

            # 1. Dégage les outliers -> deviennent NaN
            cleaned_data[column] = cleaned_data[column].where(
                cleaned_data[column].between(b1, b2)
            )
            # 2. Remplit les NaN (d'origine + outliers) par la médiane apprise
            cleaned_data[column] = cleaned_data[column].fillna(fill_val)

        return cleaned_data

    def transform_reverse(self):
        """
        Missing-value imputation is not directly reversible.
        """

        raise NotImplementedError(
            "Clean transformations cannot be reversed "
            "without preserving the original missing-value mask."
        )
