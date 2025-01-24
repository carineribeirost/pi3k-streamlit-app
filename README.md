# pi3k-streamlit-app

# PI3K Activity Predictor

This project is a Streamlit application that predicts PI3Kα activity based on molecular SMILES and visualizes the applicability domain of the predictions.

## Installation

1. Clone the repository:
git clone https://github.com/yourusername/pi3k-activity-predictor.git
cd pi3k-activity-predictor

2. Create a virtual environment (optional but recommended):
python -m venv environment_name
source environment_name/bin/activate 

3. Install the required packages:
pip install -r requirements.txt

## Usage

1. Run the Streamlit app:

streamlit run app.py

2. Open your web browser and go to the URL displayed in the terminal (usually http://localhost:8501).

3. Use the application:
- Upload a file with SMILES (one per line) or use the example data.
- View prediction results
- Explore visualizations including histograms, bioactive SMILES structures, and applicability domain plots.

## Project Structure

- `app.py`: Main Streamlit application file
- `pi3k_predictor/`: Package containing core functionality
- `fingerprint_generator.py`: Generates molecular fingerprints
- `predictor.py`: Makes predictions using trained models
- `molecule_visualizer.py`: Visualizes molecular structures
- `applicability_domain.py`: Calculates and visualizes applicability domain

## Dependencies

- streamlit
- pandas
- numpy
- matplotlib
- rdkit
- scikit-learn
- plotly

For a complete list of dependencies, see `requirements.txt`.