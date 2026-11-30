import sys
import pandas as pd
from DataVisualization.classes.class_pair import PairPlot


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise ValueError(f"{sys.argv[0]} : need .csv")

    df = pd.read_csv(sys.argv[1], index_col="Index")

    pair_plot = PairPlot(df)
    pair_plot.plot()
