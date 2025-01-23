import os
import glob
import pickle
import numpy as np
from typing import Tuple, List

class Predictor:
    """
    Predicts molecular activity using an ensemble of machine learning models.

    Attributes:
        model_directory (str): Path to the directory containing model files.
        threshold (float): Threshold for binary classification.
    """
    def __init__(self, model_directory: str = "model", threshold: float = 0.5):
        """
        Initializes the Predictor with the specified parameters.

        Args:
            model_directory (str): Directory containing model files (default: 'model').
            threshold (float): Threshold for binary classification (default: 0.5).
        """
        self.model_directory = model_directory
        self.models = self.load_models()
        self.threshold = threshold

    def load_models(self) -> List:
        """
        Loads all models from the specified directory.

        Returns:
            List: A list of loaded models.
        """
        model_paths = glob.glob(os.path.join(self.model_directory, "*.pkl"))
        model_list = []

        for model_path in model_paths:
            with open(model_path, "rb") as file:
                model = pickle.load(file)
                model_list.append(model)

        return model_list

    def ensemble_predict(self, x_test: np.ndarray) -> List[float]:
        """
        Calculates the mean prediction probability across all models for each input.

        Args:
            x_test (np.ndarray): Array-like, shape (n_samples, n_features).

        Returns:
            List[float]: Mean prediction probabilities for each sample.
        """
        prediction_list = [model.predict_proba(x_test) for model in self.models]

        final_vote = []
        for i in range(len(x_test)):
            ballot = sum(pred[i][1] for pred in prediction_list)
            fvote = ballot / len(self.models)
            final_vote.append(fvote)

        return final_vote

    def binary_pred(self, prob_list: List[float]) -> np.ndarray:
        """
        Converts probability predictions to binary predictions based on the threshold.

        Args:
            prob_list (List[float]): List of prediction probabilities.

        Returns:
            np.ndarray: Binary predictions (0 or 1).
        """
        return np.array([1 if prob >= self.threshold else 0 for prob in prob_list])

    def predict(self, x_test: np.ndarray) -> Tuple[List[float], np.ndarray]:
        """
        Performs ensemble prediction and returns both probabilities and binary predictions.

        Args:
            x_test (np.ndarray): Array-like, shape (n_samples, n_features).

        Returns:
            Tuple[List[float], np.ndarray]: A tuple containing:
                - List of probabilities.
                - Binary predictions (0 or 1).
        """
        probabilities = self.ensemble_predict(x_test)
        binary_predictions = self.binary_pred(probabilities)
        return probabilities, binary_predictions
