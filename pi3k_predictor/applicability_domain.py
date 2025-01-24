import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import plotly.graph_objects as go
from typing import Tuple
from qsar_ad.applicability_domain import kNNDomain

TRAIN_DATA = pd.read_csv('data/train_data_complete.csv')

TRAIN_FINGERPRINTS = TRAIN_DATA.iloc[:, 4:-4] 
TRAIN_PCA = TRAIN_DATA[['PCA0', 'PCA1']]
TRAIN_LEVERAGE = TRAIN_DATA['leverage']
TRAIN_DISTANCE = TRAIN_DATA['distance']

LEVERAGE_THRESHOLD = 0.0022
MAX_DISTANCE = 1.9880

class ApplicabilityDomain:
    def __init__(self):
        self.leverage_threshold = LEVERAGE_THRESHOLD
        self.max_distance = MAX_DISTANCE
        self.pca = PCA(n_components=2)
        self.pca.fit(TRAIN_FINGERPRINTS)
        self.user_pca_df = None

    def calculate_leverage(self, X_target: pd.DataFrame) -> np.ndarray:
        X_train = TRAIN_PCA.values
        X_target = X_target

        xtx_inv = np.linalg.inv(np.dot(X_train.T, X_train))
        leverages = list()
        for idx, row in X_target.iterrows():
            transposed_row = np.transpose(row)
            leverage = np.dot(np.dot(row, xtx_inv), transposed_row)
            leverages.append(leverage.round(4))

        leverages = np.diagonal(np.dot(np.dot(X_target, xtx_inv), X_target.T))
        
        return leverages

    def calc_appli_domain(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
        appli_domain = kNNDomain(TRAIN_PCA)
        avg_distance = appli_domain.calculate_applicability_domain(data)
        df_internal_dist = pd.DataFrame(np.transpose(avg_distance), columns=["distance", "in"])
        return df_internal_dist, appli_domain.ad_threshold

    def calculate_user_data_metrics(self, user_fingerprints: pd.DataFrame) -> pd.DataFrame:
        # Aplicar PCA
        user_pca = self.pca.transform(user_fingerprints)
        self.user_pca_df = pd.DataFrame(user_pca, columns = ["PCA0", "PCA1"])
        
        # Calcular leverage
        user_leverages = self.calculate_leverage(self.user_pca_df)
        
        # Calcular distâncias
        user_distances, _ = self.calc_appli_domain(pd.DataFrame(user_pca, columns=['PCA0', 'PCA1']))
        
        # Criar DataFrame com os resultados
        results = pd.DataFrame({
            'PCA0': user_pca[:, 0],
            'PCA1': user_pca[:, 1],
            'leverage': user_leverages,
            'distance': user_distances['distance']
        })
        
        return results

    def generate_applicability_domain_plot(self, user_data: pd.DataFrame = None) -> Tuple[go.Figure, go.Figure, go.Figure]:
        # Create the full applicability domain plot
        fig_full = go.Figure()

        # Add training data to the full plot
        fig_full.add_trace(go.Scatter(
            x=TRAIN_DISTANCE,
            y=TRAIN_LEVERAGE,
            mode="markers",
            name="Training Set",
            marker=dict(size=4, color='rgba(128, 128, 128, 0.5)')
        ))

        # Add user data to the full plot, if provided
        if user_data is not None:
            fig_full.add_trace(go.Scatter(
                x=user_data["Distance"],
                y=user_data["Leverage"],
                mode="markers",
                name="User Data",
                marker=dict(size=6, color='rgba(255, 0, 0, 0.7)', symbol='star')
            ))

        # Add boundary lines to the full plot
        fig_full.add_shape(go.layout.Shape(
            type="line",
            x0=self.max_distance,
            x1=self.max_distance,
            y0=0,
            y1=self.leverage_threshold,
            line=dict(color="red", width=2, dash="dashdot"),
        ))

        fig_full.add_shape(go.layout.Shape(
            type="line",
            x0=0,
            x1=self.max_distance,
            y0=self.leverage_threshold,
            y1=self.leverage_threshold,
            line=dict(color="red", width=2, dash="dashdot"),
        ))

        # Update layout for the full plot
        fig_full.update_layout(
            title="Applicability Domain Visualization - Full",
            xaxis_title="Mean Euclidean Distance",
            yaxis_title="Leverage",
            width=800,
            height=600,
        )

        # Create the zoomed-in applicability domain plot
        fig_zoom = go.Figure()

        # Add training data to the zoomed-in plot
        fig_zoom.add_trace(go.Scatter(
            x=TRAIN_DISTANCE,
            y=TRAIN_LEVERAGE,
            mode="markers",
            name="Training Set",
            marker=dict(size=4, color='rgba(128, 128, 128, 0.5)')
        ))

        # Add user data to the zoomed-in plot, if provided
        if user_data is not None:
            fig_zoom.add_trace(go.Scatter(
                x=user_data["Distance"],
                y=user_data["Leverage"],
                mode="markers",
                name="User Data",
                marker=dict(size=6, color='rgba(255, 0, 0, 0.7)', symbol='star')
            ))

        # Define the x-axis range for the zoomed-in plot
        max_user_distance = user_data["Distance"].max() if user_data is not None else self.max_distance
        zoom_x_range = [0, max_user_distance + 0.1]

        # Update layout for the zoomed-in plot
        fig_zoom.update_layout(
            title="Applicability Domain Visualization - Zoomed In",
            xaxis_title="Mean Euclidean Distance (Zoomed)",
            yaxis_title="Leverage",
            width=800,
            height=600,
            xaxis=dict(range=zoom_x_range)
        )

        # Create the PCA plot
        fig_pca = go.Figure()

        # Add training PCA data to the PCA plot
        fig_pca.add_trace(go.Scatter(
            x=TRAIN_PCA["PCA0"],
            y=TRAIN_PCA["PCA1"],
            mode="markers",
            name="Training Set",
            marker=dict(size=4, color='rgba(128, 128, 128, 0.5)')
        ))

        # Add user PCA data to the PCA plot, if provided
        if user_data is not None:
            fig_pca.add_trace(go.Scatter(
                x=self.user_pca_df["PCA0"],
                y=self.user_pca_df["PCA1"],
                mode="markers",
                name="User Data",
                marker=dict(size=6, color='rgba(255, 0, 0, 0.7)', symbol='star')
            ))

        # Update layout for the PCA plot
        fig_pca.update_layout(
            title="PCA Visualization",
            xaxis_title="PCA Component 0",
            yaxis_title="PCA Component 1",
            width=800,
            height=600,
        )

        return fig_full, fig_zoom, fig_pca

