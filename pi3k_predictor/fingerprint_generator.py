import numpy as np
import pandas as pd
from typing import Tuple, List
from rdkit import Chem
from rdkit.Chem import AllChem

SELECTED_DESCRIPTORS = [
    80, 314, 350, 352, 407, 489, 523, 695,
    699, 807, 875, 896, 926, 1019, 1039, 1057,
    1088, 1097, 1114, 1152, 1160, 1171, 1199, 1357,
    1385, 1452, 1480, 1487, 1535, 1722, 1855, 1866
]


class FingerprintGenerator:
    """
    Generates molecular fingerprints using the RDKit library.

    Attributes:
        radius (int): Radius for the Morgan fingerprint.
        n_bits (int): Number of bits in the fingerprint vector.
    """
    def __init__(self, radius: int = 3, n_bits: int = 2048):
        """
        Initializes the FingerprintGenerator with the specified parameters.

        Args:
            radius (int): Radius for the Morgan fingerprint (default: 3).
            n_bits (int): Number of bits in the fingerprint vector (default: 2048).
        """
        self.radius = radius
        self.n_bits = n_bits

    def _compute_single_fp_descriptor(self, smiles: str) -> np.ndarray:
        """
        Computes the fingerprint for a single SMILES string.

        Args:
            smiles (str): SMILES string of the molecule.

        Returns:
            np.ndarray: Fingerprint vector as a NumPy array, or None if processing fails.
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
        except Exception:
            print(f"Error processing SMILES: {smiles}")
            return None

        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(
                mol, radius=self.radius, nBits=self.n_bits
            )
            return np.array(fp)

        return None

    def compute_fp_descriptors(self, smiles_list: List[str]) -> Tuple[np.ndarray, List[int]]:
        """
        Generates fingerprints for a list of SMILES strings.

        Args:
            smiles_list (List[str]): List of SMILES strings.

        Returns:
            Tuple[np.ndarray, List[int]]: A tuple containing:
                - 2D NumPy array of fingerprint vectors.
                - List of indices for successfully processed SMILES.
        """
        idx_to_keep = []
        descriptors = []

        for i, smiles in enumerate(smiles_list):
            fp = self._compute_single_fp_descriptor(smiles)
            if fp is not None:
                idx_to_keep.append(i)
                descriptors.append(fp)

        return np.vstack(descriptors), idx_to_keep

    def generate_descriptors(
        self, df: pd.DataFrame, smiles_column: str = "canonical_smiles"
    ) -> Tuple[pd.DataFrame, List[int]]:
        """
        Generates descriptors for molecules in a DataFrame.

        Args:
            df (pd.DataFrame): DataFrame containing molecule data.
            smiles_column (str): Column name with SMILES strings (default: 'canonical_smiles').

        Returns:
            Tuple[pd.DataFrame, List[int]]: A tuple containing:
                - DataFrame with selected descriptors.
                - List of indices for successfully processed rows.
        """
        smiles_list = np.array(df[smiles_column])
        descriptors, idx = self.compute_fp_descriptors(smiles_list)
        df_descriptors = pd.DataFrame(descriptors)
        df_descriptors = df_descriptors.filter(SELECTED_DESCRIPTORS)
        return df_descriptors, idx

    def save_descriptors(
        self, df_descriptors: pd.DataFrame, output_file: str = "descriptors_molecule.csv"
    ) -> None:
        """
        Saves descriptors to a CSV file.

        Args:
            df_descriptors (pd.DataFrame): DataFrame containing descriptors.
            output_file (str): Path to the output file (default: 'descriptors_molecule.csv').
        """
        df_descriptors.to_csv(output_file, index=False)

