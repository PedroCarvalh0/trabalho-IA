"""
Compara as três versões do motor (inicial ReLU, apostila, aprimorada) com as
mesmas entradas e gera os artefatos usados no relatório:

  resultados/metricas.json          números de todas as tabelas
  resultados/mapas_entropia.png      entropia preditiva no plano (3 versões)
  resultados/mapas_epistemica.png    variância epistêmica no plano (3 versões)
  resultados/cobertura_risco.png     curva de predição seletiva

Uso:  python comparar_versoes.py
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.datasets import make_moons  # noqa: E402

RAIZ = Path(__file__).parent
sys.path[:0] = [str(RAIZ / "versao_inicial"), str(RAIZ / "versao_aprimorada")]
warnings.filterwarnings("ignore")

from metricas import (  # noqa: E402
    brier_score,
    curva_cobertura_risco,
    entropia_aleatoria,
    expected_calibration_error,
    informacao_mutua_bald,
)
from model_ensemble import UncertaintyClassifier, get_training_data  # noqa: E402
from model_ensemble_v1 import UncertaintyClassifierV1  # noqa: E402
from model_ensemble_v3 import UncertaintyClassifierV3  # noqa: E402

SAIDA = RAIZ / "resultados"
SAIDA.mkdir(exist_ok=True)

VERSOES = {
    "v1 Inicial (ReLU)": UncertaintyClassifierV1,
    "v2 Apostila (tanh+L2 forte)": UncertaintyClassifier,
    "v3 Aprimorada (âncoras filtradas)": UncertaintyClassifierV3,
}
PONTOS = {
    "Cliente Padrão [0.1, 0.2]": [0.1, 0.2],
    "Cliente Fronteira [0.5, 0.25]": [0.5, 0.25],
    "Cliente Anômalo [8.5, -6.0]": [8.5, -6.0],
    "Teste1 [0.0, 0.0]": [0.0, 0.0],
    "Teste1 [1.0, 0.5]": [1.0, 0.5],
    "Teste2 [10, 10]": [10.0, 10.0],
    "Teste2 [-8, 12]": [-8.0, 12.0],
    "Teste3 in [0.2, 0.1]": [0.2, 0.1],
    "Teste3 out [15, -15]": [15.0, -15.0],
}

X_tr, y_tr = get_training_data()
X_te, y_te = make_moons(n_samples=600, noise=0.15, random_state=7)
rng = np.random.default_rng(0)
theta, raio = rng.uniform(0, 2 * np.pi, 300), rng.uniform(6, 20, 300)
X_ood = np.c_[raio * np.cos(theta) + 0.5, raio * np.sin(theta) + 0.25]

resultados, modelos = {}, {}
for nome, Classe in VERSOES.items():
    print(f"Treinando {nome} ...")
    clf = Classe(n_models=5, entropy_threshold=0.45).fit(X_tr, y_tr)
    modelos[nome] = clf

    pts = clf.predict_with_uncertainty(np.array(list(PONTOS.values())))
    te = clf.predict_with_uncertainty(X_te)
    ood = clf.predict_with_uncertainty(X_ood)

    resultados[nome] = {
        "pontos": {
            p: {
                "p_classe1": round(float(pts["mean_probs"][i, 1]), 4),
                "entropia": round(float(pts["entropy"][i]), 4),
                "epistemica": float(f"{pts['epistemic_uncertainty'][i]:.3e}"),
                "abstem": bool(pts["abstain"][i]),
            }
            for i, p in enumerate(PONTOS)
        },
        "teste_in_dist": {
            "acuracia": round(float(np.mean(te["predictions"] == y_te)), 4),
            "ece": round(expected_calibration_error(te["mean_probs"], y_te), 4),
            "brier": round(brier_score(te["mean_probs"], y_te), 4),
            "taxa_abstencao": round(float(te["abstain"].mean()), 4),
            "entropia_media": round(float(te["entropy"].mean()), 4),
            "epistemica_media": float(f"{te['epistemic_uncertainty'].mean():.3e}"),
            "bald_medio": float(f"{informacao_mutua_bald(te['all_probs']).mean():.3e}"),
            "aleatoria_media": round(float(entropia_aleatoria(te["all_probs"]).mean()), 4),
        },
        "anel_ood": {
            "taxa_abstencao": round(float(ood["abstain"].mean()), 4),
            "entropia_media": round(float(ood["entropy"].mean()), 4),
            "epistemica_media": float(f"{ood['epistemic_uncertainty'].mean():.3e}"),
            "bald_medio": float(f"{informacao_mutua_bald(ood['all_probs']).mean():.3e}"),
            "confianca_max_media": round(float(ood["mean_probs"].max(axis=1).mean()), 4),
        },
        "cobertura_risco": curva_cobertura_risco(
            te["mean_probs"], y_te, te["entropy"], np.linspace(0.0, 0.70, 36)
        ),
    }

(SAIDA / "metricas.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")

# ---------------------------------------------------------------- mapas
xx, yy = np.meshgrid(np.linspace(-20, 20, 241), np.linspace(-20, 20, 241))
grade = np.c_[xx.ravel(), yy.ravel()]
for chave, titulo, arquivo, cmap in [
    ("entropy", "Entropia preditiva H(y|x)", "mapas_entropia.png", "viridis"),
    ("epistemic_uncertainty", "Variância epistêmica entre modelos", "mapas_epistemica.png", "magma"),
]:
    fig, eixos = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for ax, (nome, clf) in zip(eixos, modelos.items()):
        # clip: com p=1.0 exato, -p*ln(p+eps) dá -1e-12 e cairia fora dos níveis
        z = np.clip(clf.predict_with_uncertainty(grade)[chave].reshape(xx.shape), 0, None)
        im = ax.contourf(xx, yy, z, levels=np.linspace(0, z.max() + 1e-9, 31), cmap=cmap)
        ax.scatter(X_tr[:, 0], X_tr[:, 1], c=y_tr, s=3, cmap="coolwarm", alpha=0.6)
        for (px, py), m in [((0.1, 0.2), "o"), ((0.5, 0.25), "s"), ((8.5, -6.0), "X"), ((15, -15), "*")]:
            ax.scatter(px, py, marker=m, s=90, c="white", edgecolors="black")
        ax.set_title(nome, fontsize=10)
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(titulo)
    fig.savefig(SAIDA / arquivo, dpi=110)
    plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
for nome, r in resultados.items():
    _, cob, risco = zip(*r["cobertura_risco"])
    ax.plot(cob, risco, marker=".", label=nome)
ax.axvline(1.0, color="gray", lw=0.5)
ax.set_xlabel("Cobertura (fração decidida automaticamente)")
ax.set_ylabel("Risco (taxa de erro nas decisões automáticas)")
ax.set_title("Predição seletiva: cobertura × risco (variando τ)")
ax.legend()
fig.savefig(SAIDA / "cobertura_risco.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- resumo no terminal
print("\n" + "=" * 92)
print(f"{'Versão':36}{'Acurácia':>9}{'ECE':>8}{'Brier':>8}{'Abst.IN':>9}{'Abst.OOD':>10}{'Conf.OOD':>10}")
for nome, r in resultados.items():
    t, o = r["teste_in_dist"], r["anel_ood"]
    print(
        f"{nome:36}{t['acuracia']:>9.3f}{t['ece']:>8.3f}{t['brier']:>8.3f}"
        f"{t['taxa_abstencao']:>9.1%}{o['taxa_abstencao']:>10.1%}{o['confianca_max_media']:>10.3f}"
    )
print(f"\nArtefatos salvos em {SAIDA}")
