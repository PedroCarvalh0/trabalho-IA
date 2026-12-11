"""
Mesma suíte da apostila, aplicada à versão INICIAL (ReLU, comitê homogêneo,
sem ancoragem). Resultado ESPERADO: 1 passou, 2 falharam — reproduz a Seção 03.

Execute explicitamente com:  pytest versao_inicial -v
(Fica fora da execução padrão via pytest.ini para não quebrar o Quality Gate.)
"""
import numpy as np
import pytest

from model_ensemble_v1 import UncertaintyClassifierV1, get_training_data


@pytest.fixture(scope="module")
def trained_system():
    X_train, y_train = get_training_data()
    clf = UncertaintyClassifierV1(n_models=5, entropy_threshold=0.45)
    clf.fit(X_train, y_train)
    return clf


def test_baixa_incerteza_em_dados_conhecidos(trained_system):
    amostra_segura = np.array([[0.0, 0.0], [1.0, 0.5]])
    res = trained_system.predict_with_uncertainty(amostra_segura)
    assert np.all(res["entropy"] < 0.25), "Entropia alta demais para dados conhecidos!"
    assert not np.any(res["abstain"]), "Sistema absteve-se indevidamente em casos claros."


def test_alta_incerteza_e_abstencao_em_dados_ood(trained_system):
    amostras_anomalia = np.array([[10.0, 10.0], [-8.0, 12.0]])
    res = trained_system.predict_with_uncertainty(amostras_anomalia)
    assert np.all(res["abstain"]), "FALHA DE SEGURANÇA: Resposta automática para dado anômalo!"


def test_consistencia_incerteza_epistemica(trained_system):
    in_dist = np.array([[0.2, 0.1]])
    out_dist = np.array([[15.0, -15.0]])
    epistemic_in = trained_system.predict_with_uncertainty(in_dist)["epistemic_uncertainty"][0]
    epistemic_out = trained_system.predict_with_uncertainty(out_dist)["epistemic_uncertainty"][0]
    assert epistemic_out > epistemic_in, "Incerteza epistêmica não aumentou fora da distribuição."
