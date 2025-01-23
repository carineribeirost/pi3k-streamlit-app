import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw

def visualize_bioactive_smiles(bioactive_smiles):
    if bioactive_smiles:
        st.write(f"Displaying {len(bioactive_smiles)} bioactive molecules:")
        for smiles in bioactive_smiles:
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                img = Draw.MolToImage(mol)
                st.image(img, caption=smiles)
            else:
                st.write(f"Invalid SMILES: {smiles}")
    else:
        st.write("No bioactive SMILES found in the prediction results.")
