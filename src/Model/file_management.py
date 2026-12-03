import json
import numpy as np
from src.macro import EXPORT_FILE, IMPORT_FILE

class FileManagement:
    
    @staticmethod
    def export_model(filepath: str    = EXPORT_FILE,
                     weights: dict    = None,
                     mean: np.ndarray = None,
                     std: np.ndarray  = None,
                     features: list   = None
        ):
        """
        Sauvegarde les paramètres du modèle entraîné dans un fichier JSON.
        
        :param filepath: Chemin du fichier de sortie (ex: 'model_params.json')
        :param weights: Dictionnaire {'Gryffindor': array_thetas, ...} (inclut le biais en index 0)
        :param mean: Vecteur NumPy des moyennes de chaque matière (train)
        :param std: Vecteur NumPy des écarts-types de chaque matière (train)
        :param features: Liste des noms des colonnes utilisées (pour garder le bon ordre)
        """

        data = {
            "features": features,
            "scaling": {
                "mean": mean.tolist(),
                "std": std.tolist()
            },
            # Conversion des arrays NumPy en listes pour le JSON
            "weights": {house: theta.tolist() for house, theta in weights.items()}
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
                "mean": np.array(data["scaling"]["mean"]),
                "std": np.array(data["scaling"]["std"]),
                "weights": {house: np.array(theta) for house, theta in data["weights"].items()}
            }

        except (IOError, KeyError, json.JSONDecodeError) as e:
            raise RuntimeError(f"Impossible de charger le modèle depuis {filepath} : {e}")
