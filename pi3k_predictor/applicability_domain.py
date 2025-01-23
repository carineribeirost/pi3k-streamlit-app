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
        user_pca_df = pd.DataFrame(user_pca, columns = ["PCA1", "PCA2"])
        
        # Calcular leverage
        user_leverages = self.calculate_leverage(user_pca_df)
        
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

    def generate_applicability_domain_plot(self, user_data: pd.DataFrame = None) -> go.Figure:
        fig = go.Figure()

        # Adicionar dados de treinamento
        fig.add_trace(go.Scatter(
            x=TRAIN_DISTANCE,
            y=TRAIN_LEVERAGE,
            mode="markers",
            name="Training Set",
            marker=dict(size=4, color='rgba(128, 128, 128, 0.5)')
        ))

        # Adicionar dados do usuário, se fornecidos
        if user_data is not None:
            fig.add_trace(go.Scatter(
                x=user_data["Distance"],
                y=user_data["Leverage"],
                mode="markers",
                name="User Data",
                marker=dict(size=6, color='rgba(255, 0, 0, 0.7)', symbol='star')
            ))

        # Adicionar linhas de limite
        fig.add_shape(go.layout.Shape(
            type="line",
            x0=self.max_distance,
            x1=self.max_distance,
            y0=0,
            y1=self.leverage_threshold,
            line=dict(color="red", width=2, dash="dashdot"),
        ))

        fig.add_shape(go.layout.Shape(
            type="line",
            x0=0,
            x1=self.max_distance,
            y0=self.leverage_threshold,
            y1=self.leverage_threshold,
            line=dict(color="red", width=2, dash="dashdot"),
        ))

        # Atualizar layout
        fig.update_layout(
            title="Applicability Domain Visualization",
            xaxis_title="Mean Euclidean Distance",
            yaxis_title="Leverage",
            width=800,
            height=600,
        )

        return fig
