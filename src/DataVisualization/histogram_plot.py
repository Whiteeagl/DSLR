import sys
import pandas as pd
from classes.class_histogram import Histogram

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise ValueError(f"{sys.argv[0]} : need .csv")

    df = pd.read_csv(sys.argv[1], index_col="Index")
    hist = Histogram(df)

    hist.draw_homogeneite()
