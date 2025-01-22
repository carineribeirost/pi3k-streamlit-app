import streamlit as st
import pandas as pd
import numpy as np
from fingerprint_generator import FingerprintGenerator
from predictor import Predictor

# Set up page configuration
st.set_page_config(page_title="PI3K Predictor", layout="wide")

# Initialize FingerprintGenerator and Predictor
fp_generator = FingerprintGenerator(radius=3, n_bits=2048)
predictor = Predictor(model_directory='model', threshold=0.5)

# Title and description
st.title("PI3K Activity Predictor")
st.write("Upload a file with SMILES to predict PI3K activity.")

# File uploader
uploaded_file = st.file_uploader("Choose a CSV file with SMILES", type="csv")

if uploaded_file is not None:
    # Read the uploaded file
    df = pd.read_csv(uploaded_file)
    st.write("Uploaded data:", df.head())

    # Generate fingerprints
    st.write("Generating molecular fingerprints...")
    df_descriptors, idx = fp_generator.generate_and_save_descriptors(df, smiles_column='SMILES')
    st.write("Fingerprints generated successfully.")

    # Make predictions
    st.write("Making predictions...")
    probabilities, binary_predictions = predictor.predict(df_descriptors)

    # Add predictions to the dataframe
    df['Probability'] = probabilities
    df['Prediction'] = binary_predictions

    # Display results
    st.write("Prediction Results:")
    st.dataframe(df)

    # Download results
    csv = df.to_csv(index=False)
    st.download_button(
        label="Download results as CSV",
        data=csv,
        file_name="pi3k_predictions.csv",
        mime="text/csv",
    )

    # Visualization (you can add more here)
    st.subheader("Prediction Distribution")
    st.histogram(df['Probability'])

# Add any additional features or information
st.sidebar.header("About")
st.sidebar.info("This app predicts PI3K activity based on molecular SMILES.")

 
