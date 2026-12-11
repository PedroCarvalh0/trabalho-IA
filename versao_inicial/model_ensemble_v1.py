"""
Versão INICIAL (ingênua) do motor — reproduz intencionalmente o "falso consenso"
descrito na Seção 03 da apostila.

Diferenças em relação à versão corrigida (../model_ensemble.py):
  - Ativação ReLU (sem limite superior)         -> extrapolação linear infinita;
  - Comitê homogêneo: mesma arquitetura e alpha  -> viés indutivo compartilhado;
  - Treino apenas nos dados reais                -> sem Outlier Exposure.
"""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier


class UncertaintyClassifierV1:
    def __init__(self, n_models=5, entropy_threshold=0.45):
        self.n_models = n_models
        self.entropy_threshold = entropy_threshold
        self.models = [
            MLPClassifier(
                hidden_layer_sizes=(32, 32),
                activation="relu",
                alpha=1e-4,
                max_iter=1000,
                random_state=i,
            )
            for i in range(n_models)
        ]

    def fit(self, X, y):
        for model in self.models:
            model.fit(X, y)
        return self

    def predict_with_uncertainty(self, X):
        all_probs = np.array([model.predict_proba(X) for model in self.models])
        mean_probs = np.mean(all_probs, axis=0)
        epsilon = 1e-12
        entropy = -np.sum(mean_probs * np.log(mean_probs + epsilon), axis=1)
        epistemic_var = np.mean(np.var(all_probs, axis=0), axis=1)
        predictions = np.argmax(mean_probs, axis=1)
        abstain = entropy > self.entropy_threshold
        return {
            "predictions": predictions,
            "mean_probs": mean_probs,
            "entropy": entropy,
            "epistemic_uncertainty": epistemic_var,
            "abstain": abstain,
            "all_probs": all_probs,
        }


def get_training_data():
    return make_moons(n_samples=600, noise=0.15, random_state=42)
