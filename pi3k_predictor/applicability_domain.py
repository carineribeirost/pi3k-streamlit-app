import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import plotly.graph_objects as go
from typing import Tuple
from qsar_ad.applicability_domain import kNNDomain
from sklearn.neighbors import NearestNeighbors


TRAIN_DATA = pd.read_csv('data/train_data_complete.csv')

TRAIN_FINGERPRINTS = TRAIN_DATA.iloc[:, 4:-4] 

LEVERAGE_THRESHOLD = 0.0228
KNN_THRESHOLD = 7.0885
REGULARIZATION_LAMBDA = 1e-6  # Regularization parameter for numerical stability

class ApplicabilityDomain:
    def __init__(self):
        self.leverage_threshold = LEVERAGE_THRESHOLD
        self.max_distance = KNN_THRESHOLD
        self.pca = PCA(n_components=2)
        self.pca.fit(TRAIN_FINGERPRINTS)
        self.user_pca_df = None

    def calculate_KNN(self, X_target: pd.DataFrame) -> np.ndarray:
        # Apply regularization to covariance matrix for numerical stability
        cov_matrix = np.cov(TRAIN_FINGERPRINTS.T)
        regularized_cov = cov_matrix + REGULARIZATION_LAMBDA * np.eye(cov_matrix.shape[0])
        VI = np.linalg.inv(regularized_cov)
        knn = NearestNeighbors(metric='mahalanobis', metric_params={'VI': VI}, n_neighbors=11)
        knn.fit(TRAIN_FINGERPRINTS)

        train_distances, _ = knn.kneighbors(TRAIN_FINGERPRINTS)
        train_knn = train_distances[:, 1:].mean(axis=1) 

        target_distances, _ = knn.kneighbors(X_target)
        target_knn = target_distances[:, :10].mean(axis=1)
        

        return train_knn, target_knn

    def calculate_leverage(self, X_target: pd.DataFrame) -> np.ndarray:
        X_train = np.array(TRAIN_FINGERPRINTS)
        X_target = np.array(X_target)

        H = X_train @ np.linalg.pinv(X_train.T @ X_train) @ X_train.T
        train_leverage = np.diag(H)

        target_leverage = np.sum(X_target @ np.linalg.pinv(X_train.T @ X_train) * X_target, axis=1)

        return train_leverage, target_leverage

    def calc_appli_domain(self, X_target: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
        train_knn, target_knn = self.calculate_KNN(X_target)
        train_leverage, target_leverage = self.calculate_leverage(X_target)


        train_results = pd.DataFrame({'Dataset': 'train',
                                         'KNN_Distance': train_knn,
                                         'Leverage': train_leverage,
                                         'KNN_In_Domain': train_knn <= KNN_THRESHOLD,
                                         'Leverage_In_Domain': train_leverage <= LEVERAGE_THRESHOLD,
                                         'In_Applicability_Domain': (train_knn <= KNN_THRESHOLD) & (train_leverage <= LEVERAGE_THRESHOLD)})
        
        
        target_results = pd.DataFrame({'Dataset': 'target',
                                         'KNN_Distance': target_knn,
                                         'Leverage': target_leverage,
                                         'KNN_In_Domain': target_knn <= KNN_THRESHOLD,
                                         'Leverage_In_Domain': target_leverage <= LEVERAGE_THRESHOLD,
                                         'In_Applicability_Domain': (target_knn <= KNN_THRESHOLD) & (target_leverage <= LEVERAGE_THRESHOLD)})
       
        return train_results, target_results

    def generate_applicability_domain_plot(self, train_lev, train_knn, target_lev, target_knn) -> Tuple[go.Figure, go.Figure, go.Figure]:
        import matplotlib.pyplot as plt
        import scienceplots

        plt.style.use(['science', 'ieee', 'no-latex'])

        # Criar a figura e os eixos
        fig, ax = plt.subplots(figsize=(6, 4))

        # 1. Dataset Interno
        ax.scatter(
            train_knn,
            train_lev,
            label="Training Set",
            color='#1f77b4',
            s=10,  
            alpha=0.7
        )

        # 2. Dataset Externo
        ax.scatter(
            target_knn,
            target_lev,
            label="User Data",
            color="#00CC00",  # Cor verde brilhante solicitada
            s=10,
            alpha=0.7
        )

        # 1. Linha Vertical (KNN)
        ax.plot(
            [KNN_THRESHOLD, KNN_THRESHOLD],  
            [0, LEVERAGE_THRESHOLD],         
            color="red",
            linestyle="dashdot",  # Estilo de linha solicitado
            linewidth=1.5
        )

        # 2. Linha Horizontal (Leverage)
        ax.plot(
            [0, KNN_THRESHOLD],         # Coordenadas X (de 0 até o outro limiar)
            [LEVERAGE_THRESHOLD, LEVERAGE_THRESHOLD], # Coordenadas Y (fixas)
            color="red",
            linestyle="dashdot",
            linewidth=1.5
        )

        # Criar o texto da anotação
        text_str = f"KNN Threshold = {KNN_THRESHOLD:.4f}\nLeverage Threshold = {LEVERAGE_THRESHOLD:.4f}"

        # Definir propriedades da caixa de texto
        props = dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', linewidth=1)

        # Adicionar o texto
        ax.text(
            KNN_THRESHOLD * 0.10, 
            LEVERAGE_THRESHOLD * 0.8, 
            text_str,
            transform=ax.transData, 
            fontsize=8, 
            va='top', 
            ha='left',
            bbox=props
        )

        # --- Atualizar Layout (rótulos e legenda) ---
        ax.set_xlabel("Average KNN Distance")
        ax.set_ylabel("Leverage")

        # Ajustar limites (o plotly começa em 0 por padrão)
        ax.set_xlim(left=0, right=KNN_THRESHOLD * 1.05)
        ax.set_ylim(bottom=0, top=LEVERAGE_THRESHOLD * 1.5)

        # Adicionar legenda (fora da área de plotagem, como no seu original)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        return fig
