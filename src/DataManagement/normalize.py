from .data_transformer import DataTransformer as DT
from .stats import Stats, ALL_COLUMNS
import numpy as np


def _extract_stat(stat_result) -> np.ndarray | float:
    """Convertit un résultat de Stats (float ou dict ALL_COLUMNS) en float ou vecteur NumPy."""
    if isinstance(stat_result, dict):
        return np.array(list(stat_result.values()), dtype=np.float64)
    return stat_result


class _MinMax(DT):

    def __init__(self):

        self._min = None
        self._max = None
        self._data = None
        self._data_transformed = None

    def fit(self, data: Stats) -> "_MinMax":

        if not isinstance(data, Stats):
            raise TypeError("<class: _MinMax>, <parameter: data> : data must be a Stats instance")

        is_stacked = data.cleaned_num_data is not None
        col = None if is_stacked else ALL_COLUMNS

        self._data = np.asarray(
            data.cleaned_num_data if is_stacked else data.num_data,
            dtype=np.float64,
        )
        self._min = _extract_stat(data.min(column=col))
        self._max = _extract_stat(data.max(column=col))
        self._data_transformed = None

        return self

    def transform(self, data=None) -> np.ndarray:

        arr = self._data if data is None else np.asarray(data, dtype=np.float64)
        denom = self._max - self._min
        denom = np.where(denom == 0, 1.0, denom)

        self._data_transformed = (arr - self._min) / denom
        return self._data_transformed

    def transform_reverse(self, data=None) -> np.ndarray:

        if data is None:
            if self._data_transformed is None:
                raise ValueError("<class: _MinMax> transform_reverse requires transform before")

            arr = self._data_transformed
            self._data_transformed = None
        else:
            arr = np.asarray(data, dtype=np.float64)

        return arr * (self._max - self._min) + self._min


class _Standard(DT):

    def __init__(self):

        self._mean = None
        self._std = None
        self._data = None
        self._data_transformed = None

    def load_parameters(self, means: np.ndarray, stds: np.ndarray) -> "_Standard":
        """
        Load mean and standard deviation parameters for normalization (prediction).
        """
        self._mean = np.asarray(means, dtype=np.float64)
        self._std = np.asarray(stds, dtype=np.float64)

        if self._mean.shape != self._std.shape:
            raise ValueError("means and stds must have the same shape")

        self._data = None
        self._data_transformed = None

        return self

    def fit(self, data: Stats) -> "_Standard":

        if not isinstance(data, Stats):
            raise TypeError("<class: _Standard>, <parameter: data> : data must be a Stats instance")

        is_stacked = data.cleaned_num_data is not None
        col = None if is_stacked else ALL_COLUMNS

        self._data = np.asarray(
            data.cleaned_num_data if is_stacked else data.num_data,
            dtype=np.float64,
        )
        self._mean = _extract_stat(data.mean(column=col))
        self._std = _extract_stat(data.std(column=col))
        self._data_transformed = None

        return self

    def transform(self, data=None) -> np.ndarray:

        arr = self._data if data is None else np.asarray(data, dtype=np.float64)
        denom = np.where(self._std == 0, 1.0, self._std)

        self._data_transformed = (arr - self._mean) / denom
        return self._data_transformed

    def transform_reverse(self, data=None) -> np.ndarray:

        if data is None:
            if self._data_transformed is None:
                raise ValueError("<class: _Standard> transform_reverse requires transform before")

            arr = self._data_transformed
            self._data_transformed = None
        else:
            arr = np.asarray(data, dtype=np.float64)

        return arr * self._std + self._mean


class _Robust(DT):

    def __init__(self):

        self._q25 = None
        self._q50 = None
        self._q75 = None
        self._data = None
        self._data_transformed = None

    def fit(self, data: Stats) -> "_Robust":

        if not isinstance(data, Stats):
            raise TypeError("<class: _Robust>, <parameter: data> : data must be a Stats instance")

        is_stacked = data.cleaned_num_data is not None
        col = None if is_stacked else ALL_COLUMNS

        self._data = np.asarray(
            data.cleaned_num_data if is_stacked else data.num_data,
            dtype=np.float64,
        )
        self._q25 = _extract_stat(data.quantile(q=0.25, column=col))
        self._q50 = _extract_stat(data.quantile(q=0.50, column=col))
        self._q75 = _extract_stat(data.quantile(q=0.75, column=col))
        self._data_transformed = None

        return self

    def transform(self, data=None) -> np.ndarray:

        arr = self._data if data is None else np.asarray(data, dtype=np.float64)
        denom = self._q75 - self._q25
        denom = np.where(denom == 0, 1.0, denom)

        self._data_transformed = (arr - self._q50) / denom
        return self._data_transformed

    def transform_reverse(self, data=None) -> np.ndarray:

        if data is None:
            if self._data_transformed is None:
                raise ValueError("<class: _Robust> transform_reverse requires transform before")

            arr = self._data_transformed
            self._data_transformed = None
        else:
            arr = np.asarray(data, dtype=np.float64)

        return arr * (self._q75 - self._q25) + self._q50


class Normalize(DT):

    ALGORITHM = {
        "min-max": _MinMax,
        "standard": _Standard,
        "robust": _Robust,
    }

    def __init__(self, algo: str = "standard"):

        if algo not in self.ALGORITHM:
            raise ValueError('<Class: Normalize> : <attribut: "algo"> : key not in dico')

        self.algo = algo
        self.strat: DT = self.ALGORITHM[algo]()
        self.fitted = False

    def load_parameters(self, means: np.ndarray, stds: np.ndarray) -> "Normalize":
        """
        Load mean and standard deviation parameters for normalization (prediction).
        """
        if self.algo != "standard":
            raise ValueError('<Class: Normalize> : <method: "load_parameters"> : only for "standard" algorithm')

        self.strat.load_parameters(means=means, stds=stds)
        self.fitted = True
        return self

    def fit(self, data: Stats) -> "Normalize":

        self.strat.fit(data=data)
        self.fitted = True
        return self

    def transform(self, data=None) -> np.ndarray:

        if not self.fitted:
            raise ValueError("<Class: Normalize> : transform requires fit(data) before.")
        return self.strat.transform(data=data)

    def transform_reverse(self, data=None) -> np.ndarray:

        if not self.fitted:
            raise ValueError("<Class: Normalize> : transform_reverse requires fit(data) before.")
        return self.strat.transform_reverse(data=data)
