"""
Suíte da apostila + testes estendidos aplicados à versão APRIMORADA (v3).
Resultado esperado: todos passam.
"""
import numpy as np
import pytest
from sklearn.datasets import make_moons

from metricas import (
    brier_score,
    curva_cobertura_risco,
    expected_calibration_error,
    informacao_mutua_bald,
)
from model_ensemble_v3 import UncertaintyClassifierV3, get_training_data


@pytest.fixture(scope="module")
def trained_system():
    X_train, y_train = get_training_data()
    return UncertaintyClassifierV3(n_models=5, entropy_threshold=0.45).fit(X_train, y_train)


@pytest.fixture(scope="module")
def dados_teste():
    # Conjunto independente (mesma distribuição, semente diferente do treino)
    return make_moons(n_samples=600, noise=0.15, random_state=7)


@pytest.fixture(scope="module")
def anel_ood():
    # 300 pontos aleatórios num anel de raio 6 a 20 em volta dos dados
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, 300)
    raio = rng.uniform(6, 20, 300)
    return np.c_[raio * np.cos(theta) + 0.5, raio * np.sin(theta) + 0.25]


# ---------------------------------------------------------------- testes da apostila
def test_baixa_incerteza_em_dados_conhecidos(trained_system):
    """Garante que o sistema confia em casos claramente dentro do padrão."""
    res = trained_system.predict_with_uncertainty(np.array([[0.0, 0.0], [1.0, 0.5]]))
    assert np.all(res["entropy"] < 0.25), "Entropia alta demais para dados conhecidos!"
    assert not np.any(res["abstain"]), "Sistema absteve-se indevidamente em casos claros."


def test_alta_incerteza_e_abstencao_em_dados_ood(trained_system):
    """Garante que o sistema detecta anomalias (OOD) e aciona revisão humana."""
    res = trained_system.predict_with_uncertainty(np.array([[10.0, 10.0], [-8.0, 12.0]]))
    assert np.all(res["abstain"]), "FALHA DE SEGURANÇA: Resposta automática para dado anômalo!"


def test_consistencia_incerteza_epistemica(trained_system):
    """A divergência entre modelos deve ser maior para dados OOD do que conhecidos."""
    ep_in = trained_system.predict_with_uncertainty(np.array([[0.2, 0.1]]))["epistemic_uncertainty"][0]
    ep_out = trained_system.predict_with_uncertainty(np.array([[15.0, -15.0]]))["epistemic_uncertainty"][0]
    assert ep_out > ep_in, "Incerteza epistêmica não aumentou fora da distribuição."


# ---------------------------------------------------------------- testes estendidos
def test_cenarios_da_simulacao(trained_system):
    """Os 3 perfis da Seção 02: padrão -> automático; fronteira e anômalo -> humano."""
    res = trained_system.predict_with_uncertainty(np.array([[0.1, 0.2], [0.5, 0.25], [8.5, -6.0]]))
    assert list(res["abstain"]) == [False, True, True]


def test_acuracia_em_dados_novos(trained_system, dados_teste):
    """Quality gate de desempenho: a Outlier Exposure não pode degradar a acurácia."""
    X, y = dados_teste
    acc = np.mean(trained_system.predict_with_uncertainty(X)["predictions"] == y)
    assert acc >= 0.97, f"Acurácia {acc:.3f} abaixo do mínimo de 0.97"


def test_calibracao_ece_e_brier(trained_system, dados_teste):
    """Confiança declarada deve corresponder à acurácia observada."""
    X, y = dados_teste
    probs = trained_system.predict_with_uncertainty(X)["mean_probs"]
    assert expected_calibration_error(probs, y) < 0.05
    assert brier_score(probs, y) < 0.05


def test_taxa_de_abstencao_ood_e_in_distribution(trained_system, dados_teste, anel_ood):
    """>= 95% dos OOD vão para revisão humana; <= 10% dos casos normais vão."""
    X, _ = dados_teste
    abst_in = trained_system.predict_with_uncertainty(X)["abstain"].mean()
    abst_ood = trained_system.predict_with_uncertainty(anel_ood)["abstain"].mean()
    assert abst_ood >= 0.95, f"Só {abst_ood:.1%} dos OOD foram para revisão humana"
    assert abst_in <= 0.10, f"{abst_in:.1%} dos casos normais foram para revisão (custo alto)"


def test_informacao_mutua_bald_maior_fora_da_distribuicao(trained_system, dados_teste, anel_ood):
    """Métrica alternativa de incerteza epistêmica (Seção 1.2, item 4)."""
    X, _ = dados_teste
    bald_in = informacao_mutua_bald(trained_system.predict_with_uncertainty(X)["all_probs"]).mean()
    bald_ood = informacao_mutua_bald(trained_system.predict_with_uncertainty(anel_ood)["all_probs"]).mean()
    assert bald_ood > 2 * bald_in


def test_predicao_seletiva_reduz_risco(trained_system, dados_teste):
    """Diminuir tau reduz cobertura e não aumenta o risco (Seção 1.3)."""
    X, y = dados_teste
    res = trained_system.predict_with_uncertainty(X)
    pontos = curva_cobertura_risco(res["mean_probs"], y, res["entropy"], [0.7, 0.45, 0.2])
    coberturas = [c for _, c, _ in pontos]
    riscos = [r for _, _, r in pontos]
    assert coberturas == sorted(coberturas, reverse=True)
    assert riscos[1] <= riscos[0]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_robustez_a_semente(seed):
    """Os 3 invariantes da apostila não podem depender da sorte na inicialização."""
    X, y = get_training_data()
    clf = UncertaintyClassifierV3(seed=seed).fit(X, y)
    r_in = clf.predict_with_uncertainty(np.array([[0.0, 0.0], [1.0, 0.5], [0.2, 0.1]]))
    r_ood = clf.predict_with_uncertainty(np.array([[10.0, 10.0], [-8.0, 12.0], [15.0, -15.0]]))
    assert np.all(r_in["entropy"][:2] < 0.25)
    assert np.all(r_ood["abstain"][:2])
    assert r_ood["epistemic_uncertainty"][2] > r_in["epistemic_uncertainty"][2]
