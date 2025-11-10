import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from pi3k_predictor.fingerprint_generator import FingerprintGenerator
from pi3k_predictor.predictor import Predictor
from pi3k_predictor.molecule_visualizer import visualize_bioactive_smiles
from pi3k_predictor.applicability_domain import ApplicabilityDomain

# Set up page configuration
st.set_page_config(page_title="PI3K Predictor", layout="wide")

# Initialize FingerprintGenerator, Predictor, and ApplicabilityDomain
fp_generator = FingerprintGenerator(radius=3, n_bits=2048)
predictor = Predictor(model_directory='model', threshold=0.5)
appli_domain = ApplicabilityDomain()

# Title and description
st.title("PI3K Activity Predictor")
st.write("Upload a file with SMILES (one per line) to predict PI3K activity.")

# Function to calculate descriptors and run predictions
def process_data(df):
    st.write("Generating molecular fingerprints...")
    df_descriptors, idx = fp_generator.generate_descriptors(df, smiles_column='SMILES')
    st.write("Fingerprints generated successfully.")

    st.write("Making predictions...")
    probabilities, binary_predictions = predictor.predict(df_descriptors)

    df['Probability'] = probabilities
    df['Prediction'] = binary_predictions

    # Calculate applicability domain metrics
    train, target = appli_domain.calc_appli_domain(df_descriptors)
    train_df = train[['Leverage', 'KNN_Distance']].copy()
    train_df.rename(columns={'KNN_Distance': 'Distance'}, inplace=True)

    df['Leverage'] = target['Leverage']
    df['Distance'] = target['KNN_Distance']

    return df, train_df

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["Main", "Histogram", "Bioactive SMILES", "Applicability Domain"])

with tab1:
    # Add "Run Example" button
    if st.button("Run Example"):
        example_file_path = os.path.join('data', 'example_data.txt')
        if os.path.exists(example_file_path):
            with open(example_file_path, 'r') as file:
                smiles_list = [line.strip() for line in file]
            df = pd.DataFrame({"SMILES": smiles_list})
            st.write("Example data loaded:", df.head())
            
            df, train_df = process_data(df)
            st.session_state.results_df = df
            st.session_state.train_df = train_df
            
            st.write("Prediction Results:")
            st.dataframe(df)
            
            # Download results
            csv = df.to_csv(index=False)
            st.download_button(
                label="Download results as CSV",
                data=csv,
                file_name="example_predictions.csv",
                mime="text/csv",
            )
        else:
            st.error("Example file 'example_data.txt' not found in the 'data' folder.")

    # File uploader
    uploaded_file = st.file_uploader("Choose a text file with SMILES (one per line)", type="txt")

    if uploaded_file is not None:
        smiles_list = [line.decode("utf-8").strip() for line in uploaded_file]
        df = pd.DataFrame({"SMILES": smiles_list})
        st.write("Uploaded data:", df.head())

        df, train_df = process_data(df)
        st.session_state.results_df = df
        st.session_state.train_df = train_df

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

with tab2:
    if 'results_df' in st.session_state and st.session_state.results_df is not None:
        st.subheader("Prediction Distribution")
        fig, ax = plt.subplots()
        ax.hist(st.session_state.results_df['Probability'], bins=20)
        ax.set_xlabel('Probability')
        ax.set_ylabel('Count')
        st.pyplot(fig)
    else:
        st.write("No prediction results available. Please run predictions first.")

with tab3:
    if 'results_df' in st.session_state and st.session_state.results_df is not None:
        st.subheader("Bioactive SMILES Visualization")
        bioactive_smiles = st.session_state.results_df[st.session_state.results_df['Prediction'] == 1]['SMILES'].tolist()
        visualize_bioactive_smiles(bioactive_smiles)
    else:
        st.write("No prediction results available. Please run predictions first.")

with tab4:
    if 'results_df' in st.session_state and st.session_state.results_df is not None:
        st.subheader("Applicability Domain Visualization")
        train_lev = st.session_state.train_df["Leverage"]
        train_knn = st.session_state.train_df["Distance"]
        target_lev = st.session_state.results_df["Leverage"]
        target_knn = st.session_state.results_df["Distance"]
        fig = appli_domain.generate_applicability_domain_plot(train_lev, train_knn, target_lev, target_knn)
        st.pyplot(fig)

    else:
        st.write("No prediction results available. Please run predictions first.")

# Add any additional features or information
st.sidebar.header("About")
st.sidebar.info("This app predicts PI3K activity based on molecular SMILES.")
