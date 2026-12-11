"""
Versão APRIMORADA (v3) — mantém os três princípios da apostila e corrige os
dois efeitos colaterais observados na versão "corrigida" (v2):

  Princípios mantidos
    1. Ativação limitada (tanh);
    2. Comitê heterogêneo (5 arquiteturas diferentes + L2 diferente por modelo);
    3. Ancoragem de ruído / Outlier Exposure no espaço amplo [-20, 20].

  Ajustes (motivados pelos testes que falharam na v2)
    A. Regularização L2 calibrada (alpha 0.01–0.03 em vez de 0.5–1.2):
       a L2 forte causava SUBAJUSTE (acurácia ~90%) e entropia alta até em
       clientes padrão -> abstenção indevida (falha do teste 1).
    B. Âncoras filtradas por distância (min_anchor_distance = 1.5):
       âncoras sorteadas em cima das "luas" recebiam rótulo aleatório,
       contaminavam os dados reais e inflavam a variância DENTRO da
       distribuição, tornando-a maior que a variância fora dela (falha do teste 3).
"""
import numpy as np
from scipy.spatial import cKDTree
from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier

CONFIGS = [
    {"hidden_layer_sizes": (32, 32), "alpha": 0.010},
    {"hidden_layer_sizes": (64, 16), "alpha": 0.020},
    {"hidden_layer_sizes": (24, 24), "alpha": 0.015},
    {"hidden_layer_sizes": (48, 32), "alpha": 0.030},
    {"hidden_layer_sizes": (16, 16), "alpha": 0.010},
]


class UncertaintyClassifierV3:
    def __init__(
        self,
        n_models=5,
        entropy_threshold=0.45,
        anchor_ratio=0.5,
        anchor_range=20.0,
        min_anchor_distance=1.5,
        seed=42,
    ):
        self.n_models = n_models
        self.entropy_threshold = entropy_threshold
        self.anchor_ratio = anchor_ratio
        self.anchor_range = anchor_range
        self.min_anchor_distance = min_anchor_distance
        self.seed = seed
        self.models = [
            MLPClassifier(
                hidden_layer_sizes=CONFIGS[i % len(CONFIGS)]["hidden_layer_sizes"],
                activation="tanh",
                alpha=CONFIGS[i % len(CONFIGS)]["alpha"],
                max_iter=2000,
                random_state=seed + i,
            )
            for i in range(n_models)
        ]

    def _gerar_ancoras(self, X):
        rng = np.random.default_rng(self.seed)
        n_anchors = int(len(X) * self.anchor_ratio)
        # Sorteia candidatos de sobra e descarta os que caem perto dos dados reais
        candidatos = rng.uniform(-self.anchor_range, self.anchor_range, size=(n_anchors * 4, X.shape[1]))
        distancia, _ = cKDTree(X).query(candidatos)
        return candidatos[distancia > self.min_anchor_distance][:n_anchors]

    def fit(self, X, y):
        self.anchors_ = self._gerar_ancoras(X)
        for i, model in enumerate(self.models):
            # Rótulos conflitantes entre os modelos nas regiões vazias (Outlier Exposure)
            y_anchors = np.random.default_rng(self.seed + 100 + i).integers(0, 2, size=len(self.anchors_))
            model.fit(np.vstack([X, self.anchors_]), np.concatenate([y, y_anchors]))
        return self

    def predict_with_uncertainty(self, X):
        all_probs = np.array([model.predict_proba(X) for model in self.models])
        mean_probs = np.mean(all_probs, axis=0)
        entropy = -np.sum(mean_probs * np.log(mean_probs + 1e-12), axis=1)
        epistemic_var = np.mean(np.var(all_probs, axis=0), axis=1)
        return {
            "predictions": np.argmax(mean_probs, axis=1),
            "mean_probs": mean_probs,
            "entropy": entropy,
            "epistemic_uncertainty": epistemic_var,
            "abstain": entropy > self.entropy_threshold,
            "all_probs": all_probs,
        }


def get_training_data():
    return make_moons(n_samples=600, noise=0.15, random_state=42)
