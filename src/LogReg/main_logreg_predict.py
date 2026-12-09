import numpy as np
import pandas as pd
from DataManagement.stats import Stats
from DataManagement.data_preprocessor import DataPreprocessor as DP
from LogReg.display_class import DisplayClass
from LogReg.logreg_predict import (parser_args,
                                    load_model_weights,
                                    predict_houses,
                                    generate_csv)

if __name__ == "__main__":

    # ---------------------------------
    # 1. Parse command line arguments
    # ---------------------------------

    args = parser_args()
    dataset_path = args.dataset
    weights_path = args.weights

    # ---------------------------------
    # 2. Load dataset and model weights/normalizer
    # ---------------------------------

    df = pd.read_csv(dataset_path)
    model_data = load_model_weights(weights_path)

    features = model_data['features']
    means = np.array(model_data['means'])
    stds = np.array(model_data['stds'])
    models = model_data['models']
    houses = list(models.keys())

    stats_data = Stats(df[features])
    _dp = DP(stats_data)

    _dp.cleaner.load_parameters(
        fill_values=model_data["fill_values"],
        bounds=model_data["bounds"],
        columns=model_data["features"]
    )
    _dp.normalizer.load_parameters(
        means=means,
        stds=stds
    )
    _dp.is_fitted = True

    # ---------------------------------
    # 3. Predict house probabilities
    # ---------------------------------

    probabilities = predict_houses(stats_data, _dp, models)
    predicted_indices = np.argmax(probabilities, axis=1)
    predicted_houses = np.array(list(models.keys()))[predicted_indices]

    # ---------------------------------
    # 4. Display prediction statistics
    # ---------------------------------

    display = DisplayClass(probabilities)
    display.display_house_statistics()

    display.display_predictions(np.arange(len(predicted_houses)))

    # ---------------------------------
    # 5. Generate CSV file with predictions
    # ---------------------------------

    create_csv = generate_csv(predicted_houses, output_path='houses.csv')
    display.display_export_success(create_csv, len(predicted_houses))
