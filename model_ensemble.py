"""
Motor de classificação com quantificação de incerteza (versão CORRIGIDA).

Implementa um Deep Ensemble (comitê de M redes MLP) que, para cada entrada,
devolve além da classe prevista:
  - a probabilidade média do comitê (consenso);
  - a entropia preditiva H(y|x)  -> incerteza TOTAL;
  - a variância entre os modelos -> incerteza EPISTÊMICA;
  - a flag de abstenção (Human-in-the-Loop) quando H(y|x) > tau.

Correções arquiteturais em relação à versão inicial (ver versao_inicial/):
  1. Ativação limitada (tanh) no lugar de ReLU;
  2. Comitê heterogêneo (arquiteturas e regularização L2 diferentes);
  3. Ancoragem de ruído / Outlier Exposure no espaço amplo [-20, 20].
"""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier


class UncertaintyClassifier:
    def __init__(self, n_models=5, entropy_threshold=0.45):
        self.n_models = n_models
        self.entropy_threshold = entropy_threshold

        # Arquiteturas e regularizações variadas garantem diversidade real nas bordas
        configs = [
            {"hidden_layer_sizes": (32, 32), "alpha": 0.5},
            {"hidden_layer_sizes": (64, 16), "alpha": 1.0},
            {"hidden_layer_sizes": (24, 24), "alpha": 0.8},
            {"hidden_layer_sizes": (48, 32), "alpha": 1.2},
            {"hidden_layer_sizes": (16, 16), "alpha": 0.6},
        ]

        self.models = [
            MLPClassifier(
                hidden_layer_sizes=configs[i % len(configs)]["hidden_layer_sizes"],
                activation="tanh",
                alpha=configs[i % len(configs)]["alpha"],
                max_iter=1000,
                random_state=i,
            )
            for i in range(n_models)
        ]

    def fit(self, X, y):
        rng = np.random.default_rng(42)

        # Cobre amplamente o espaço ao redor dos dados (-20 a 20)
        n_anchors = int(len(X) * 0.5)
        X_anchors = rng.uniform(low=-20.0, high=20.0, size=(n_anchors, X.shape[1]))

        for seed, model in enumerate(self.models):
            # Rótulos conflitantes entre os modelos nas regiões vazias (Outlier Exposure)
            rng_model = np.random.default_rng(seed + 100)
            y_anchors = rng_model.integers(0, 2, size=n_anchors)

            X_aug = np.vstack([X, X_anchors])
            y_aug = np.concatenate([y, y_anchors])
            model.fit(X_aug, y_aug)
        return self

    def predict_with_uncertainty(self, X):
        # Formato (M, N, C): M modelos, N amostras, C classes
        all_probs = np.array([model.predict_proba(X) for model in self.models])

        # 1. Probabilidade média (Consenso do comitê)
        mean_probs = np.mean(all_probs, axis=0)

        # 2. Entropia Preditiva (Incerteza Total)
        epsilon = 1e-12
        entropy = -np.sum(mean_probs * np.log(mean_probs + epsilon), axis=1)

        # 3. Incerteza Epistêmica (Variância entre os modelos)
        epistemic_var = np.mean(np.var(all_probs, axis=0), axis=1)

        # 4. Regra de Abstenção (Fallback humano)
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
