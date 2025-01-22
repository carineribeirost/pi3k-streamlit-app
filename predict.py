import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import pickle
import os
import glob
import numpy as np

SELECTED_DESCRIPTORS = [
 80, 314, 350, 352, 407, 489, 523, 695,
 699, 807, 875, 896, 926, 1019, 1039, 1057,
 1088, 1097, 1114, 1152, 1160, 1171, 1199, 1357,
 1385, 1452, 1480, 1487, 1535, 1722, 1855, 1866
 ]

class FingerprintGenerator:
    def __init__(self, radius=3, n_bits=2048):
        self.radius = radius
        self.n_bits = n_bits

    def _compute_single_fp_descriptor(self, smiles):
        try:
            mol = Chem.MolFromSmiles(smiles)
        except Exception as E:
            print(f"Error processing SMILES: {smiles}")
            return None

        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=self.radius, nBits=self.n_bits)
            return np.array(fp)
        
        return None

    def compute_fp_descriptors(self, smiles_list):
        idx_to_keep = []
        descriptors = []
        for i, smiles in enumerate(smiles_list):
            fp = self._compute_single_fp_descriptor(smiles)
            if fp is not None:
                idx_to_keep.append(i)
                descriptors.append(fp)

        return np.vstack(descriptors), idx_to_keep

    def generate_and_save_descriptors(self, df, smiles_column='canonical_smiles', output_file='descriptors_molecule.csv'):
        smiles_list = np.array(df[smiles_column])
        descriptors, idx = self.compute_fp_descriptors(smiles_list)
        df_descriptors = pd.DataFrame(descriptors)
        df_descriptors = df_descriptors.filter(SELECTED_DESCRIPTORS)
        df_descriptors.to_csv(output_file, index=False)
        return df_descriptors, idx
    


class Predictor:
    def __init__(self, model_directory='model', threshold=0.5):
        self.model_directory = model_directory
        self.models = self.load_models()
        self.threshold = threshold

    def load_models(self):
        """
        Loads all models from the specified directory.
        
        Returns:
        list: A list of loaded models.
        """
        model_paths = glob.glob(os.path.join(self.model_directory, '*.pkl'))
        model_list = []
        for model_path in model_paths:
            with open(model_path, 'rb') as file:
                model = pickle.load(file)
                model_list.append(model)
        return model_list

    def ensemble_predict(self, x_test):
        """
        Calculates the mean prediction probability across all models for each input.
        
        Args:
        x_test: Array-like, shape (n_samples, n_features)
        
        Returns:
        list: Mean prediction probabilities for each sample
        """
        prediction_list = [model.predict_proba(x_test) for model in self.models]
        
        final_vote = []
        for i in range(len(x_test)):
            ballot = sum(pred[i][1] for pred in prediction_list)
            fvote = ballot / len(self.models)
            final_vote.append(fvote)
        
        return final_vote

    def binary_pred(self, prob_list):
        """
        Converts probability predictions to binary predictions based on the threshold.
        
        Args:
        prob_list: List of prediction probabilities
        
        Returns:
        numpy.array: Binary predictions (0 or 1)
        """
        return np.array([1 if prob >= self.threshold else 0 for prob in prob_list])

    def predict(self, x_test):
        """
        Performs ensemble prediction and returns both probabilities and binary predictions.
        
        Args:
        x_test: Array-like, shape (n_samples, n_features)
        
        Returns:
        tuple: (probabilities, binary_predictions)
        """
        probabilities = self.ensemble_predict(x_test)
        binary_predictions = self.binary_pred(probabilities)
        return probabilities, binary_predictions

 
