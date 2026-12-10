import json
import numpy as np
from macro import EXPORT_FILE, IMPORT_FILE


class FileManagement:

    @staticmethod
    def export_model(
            filepath: str = EXPORT_FILE,
            models: dict = None,
            means: np.ndarray = None,
            stds: np.ndarray = None,
            fill_values: dict = None,
            bounds: dict = None,
            columns: list = None,
            features: list = None
    ) -> None:
        """
        Sauvegarde les paramètres du modèle entraîné dans un fichier JSON.

        :param filepath: Chemin du fichier de sortie (ex: 'model_params.json')
        :param models: Dictionnaire {'Gryffindor': array_thetas, ...} (inclut le biais en index 0)
        :param means: Vecteur NumPy des moyennes de chaque matière (train)
        :param stds: Vecteur NumPy des écarts-types de chaque matière (train)
        :param features: Liste des noms des colonnes utilisées (pour garder le bon ordre)
        """

        data = {
            "features": features,
            "means": means.tolist(),
            "stds": stds.tolist(),
            "fill_values": {
                col: float(value)
                for col, value in fill_values.items()
            },
            "bounds": {
                col: [float(bound[0]), float(bound[1])]
                for col, bound in bounds.items()
            },
            #"columns": columns,
            # Conversion des arrays NumPy en listes pour le JSON et check si c'est un dict ou non
            "models": {
                house: {
                    "weights": np.asarray(
                        model["weights"] if isinstance(model, dict) else model.weights
                    ).tolist(),
                    "bias": float(
                        model["bias"] if isinstance(model, dict) else model.bias
                    )
                }
                for house, model in models.items()
            }
        }

        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4)
            print(f"Modèle sauvegardé avec succès dans {filepath}")

        except IOError as e:
            print(f"Erreur lors de la sauvegarde : {e}")

    @staticmethod
    def import_model(filepath: str = IMPORT_FILE) -> dict:
        """
        Charge les paramètres depuis un fichier JSON et les reconvertit en tableaux NumPy.
        """

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            return {
                "features": data["features"],
                "means": np.array(data["means"]),
                "stds": np.array(data["stds"]),
                "fill_values": data["fill_values"],
                "bounds": data["bounds"],
                #"columns": data["columns"],
                "models": {
                    house: {
                        "weights": np.array(model["weights"]),
                        "bias": float(model["bias"])
                    }
                    for house, model in data["models"].items()
                }
            }

        except (IOError, KeyError, json.JSONDecodeError) as e:
            raise RuntimeError(f"Impossible de charger le modèle depuis {filepath} : {e}")
