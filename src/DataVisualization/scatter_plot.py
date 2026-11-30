import sys
import pandas as pd

from DataVisualization.classes.class_scatter import Scatter
from DataManagement.data_preprocessor import DataPreprocessor
from DataManagement.stats import Stats

from macro import HOUSE_COL_KEY

if __name__ == "__main__":

    if len(sys.argv) != 2:
        raise ValueError(f"Usage: {sys.argv[0]} dataset.csv")

    # Read dataset
    try:
        df = pd.read_csv(sys.argv[1], index_col="Index")
    except (FileNotFoundError, pd.errors.ParserError, ValueError) as error:
        raise ValueError(f"Error reading dataset: {error}")

    if df.empty:
        raise ValueError("Error: Dataset is empty.")

    # Preprocess data
    preprocessor = DataPreprocessor()
    train_transform = preprocessor.fit_transform(data=Stats(df))["features"]

    # Get back to the dataframe (ndarray -> pd.dataframe)
    numeric_data = Stats(df).num_data
    train_transform = pd.DataFrame(
        train_transform,
        columns=numeric_data.columns,
        index=numeric_data.index
    )

    if HOUSE_COL_KEY in df.columns:
        train_transform[HOUSE_COL_KEY] = df.loc[
            train_transform.index, HOUSE_COL_KEY
        ]

    # Find the two most correlated features
    scatter = Scatter(train_transform)

    feature_1, feature_2, correlation = (
        scatter.find_strongest_correlation()
    )

    print(f"\nMost similar features: {feature_1} and {feature_2}")

    # Display scatter plot
    scatter.plot(
        feature_1,
        feature_2
    )

    # Display correlation matrix
    scatter.plot_correlation_matrix()
