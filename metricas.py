"""
Métricas de incerteza e calibração (Seções 1.2 e 1.3 da apostila).

Todas recebem `all_probs` no formato (M, N, C) — M modelos, N amostras, C classes —
ou `probs` (N, C) já agregadas, e rótulos inteiros `y` (N,).
"""
import numpy as np

EPS = 1e-12


def entropia_preditiva(mean_probs):
    """H(y|x) = -sum_c p_media * ln(p_media). Varia de 0 a ln(C)."""
    return -np.sum(mean_probs * np.log(mean_probs + EPS), axis=1)


def variancia_epistemica(all_probs):
    """(1/C) * sum_c Var_m[p_m(y=c|x)]."""
    return np.mean(np.var(all_probs, axis=0), axis=1)


def informacao_mutua_bald(all_probs):
    """I(y; theta | x) = H(media) - media(H_m). Incerteza epistêmica (BALD)."""
    h_media = entropia_preditiva(all_probs.mean(axis=0))
    h_individuais = -np.sum(all_probs * np.log(all_probs + EPS), axis=2)  # (M, N)
    return h_media - h_individuais.mean(axis=0)


def entropia_aleatoria(all_probs):
    """Média das entropias individuais: parcela aleatória (ruído dos dados)."""
    return (-np.sum(all_probs * np.log(all_probs + EPS), axis=2)).mean(axis=0)


def expected_calibration_error(probs, y, n_bins=10):
    """ECE: média ponderada de |acurácia - confiança| por faixa de confiança."""
    conf = probs.max(axis=1)
    acertos = probs.argmax(axis=1) == y
    bordas = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bordas[:-1], bordas[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs(acertos[sel].mean() - conf[sel].mean())
    return float(ece)


def brier_score(probs, y):
    """Erro quadrático médio entre probabilidades e rótulos one-hot (soma sobre classes)."""
    one_hot = np.eye(probs.shape[1])[y]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def curva_cobertura_risco(probs, y, entropia, limiares):
    """Para cada tau: cobertura (fração respondida) e risco (erro nas respondidas)."""
    erros = probs.argmax(axis=1) != y
    pontos = []
    for tau in limiares:
        aceitas = entropia <= tau
        cobertura = float(aceitas.mean())
        risco = float(erros[aceitas].mean()) if aceitas.any() else 0.0
        pontos.append((float(tau), cobertura, risco))
    return pontos
