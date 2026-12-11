# Testes de Incerteza em Sistemas com IA

Trabalho da disciplina **Qualidade e Teste de Software** (Prof. MSc. Hugo Menezes Barra).
Ele implementa o laboratório da apostila *"Testes de Incerteza em Sistemas com Inteligência Artificial"*: um comitê de redes neurais (Deep Ensemble) que mede a própria incerteza e, quando não tem certeza, manda o caso para revisão humana (*Human-in-the-Loop*).

📄 **Relatório técnico completo:** [RELATORIO.md](RELATORIO.md)

## Resumo dos resultados

| Versão | Testes da apostila | Acurácia | Abstenção em dados normais | Abstenção em dados OOD |
|---|---|---|---|---|
| v1 Inicial (ReLU) — `versao_inicial/` | **1/3** ❌ | 99,5% | 2,3% | **8,0%** (perigoso) |
| v2 "Corrigida" da apostila — raiz | **1/3** ❌ | 94,7% | **21,5%** (caro) | 99,3% |
| v3 Aprimorada — `versao_aprimorada/` | **3/3** ✅ (+9 testes extras, 12/12) | 99,5% | 4,5% | 99,7% |

- A **v1** reproduz exatamente a falha descrita na Seção 03 da apostila (`assert 0.0 > 3.2621e-07`).
- A **v2**, copiada da apostila sem alterações, **também falha em 2 dos 3 testes** neste ambiente: a regularização L2 forte e as âncoras sorteadas em cima dos dados reais provocam excesso de correção.
- A **v3** mantém os três princípios da apostila (tanh, comitê heterogêneo, Outlier Exposure), mas usa uma L2 calibrada e **descarta as âncoras que caem perto dos dados reais**. Com isso, passa em todos os testes, com 3 sementes diferentes.

![Entropia preditiva nas 3 versões](resultados/mapas_entropia.png)

## Estrutura

```
.
├── model_ensemble.py           # v2 — motor "corrigido" da apostila (Passo 2, sem alterações)
├── sim_producao.py             # Passo 3 — simulação dos 3 perfis de cliente
├── test_incerteza.py           # Passo 4 — os 3 testes da apostila (sobre a v2)
├── metricas.py                 # Entropia, variância, BALD, ECE, Brier, cobertura×risco
├── comparar_versoes.py         # Compara v1/v2/v3 e gera os gráficos de resultados/
├── conftest.py
├── versao_inicial/             # v1 — ReLU, comitê homogêneo, sem âncoras (reproduz a Seção 03)
│   ├── model_ensemble_v1.py
│   └── test_incerteza_v1.py
├── versao_aprimorada/          # v3 — correção proposta neste trabalho
│   ├── model_ensemble_v3.py
│   ├── sim_producao_v3.py
│   └── test_incerteza_v3.py    # 3 testes da apostila + 9 testes estendidos
├── resultados/                 # Saídas reais do terminal, métricas em JSON e gráficos
├── RELATORIO.md                # Relatório técnico
└── requirements.txt
```

## Passo a passo para executar

### 1. Ambiente virtual (PowerShell no Windows)

```powershell
git clone https://github.com/PedroCarvalh0/trabalho-IA.git
cd trabalho-IA
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

No Linux/macOS, ative com `source .venv/bin/activate`.
No VSCode, use `Ctrl+Shift+P` → **Python: Select Interpreter** e escolha o Python de `.venv`.

### 2. Simulação em produção

```powershell
python sim_producao.py                          # v2 (apostila)
python versao_aprimorada/sim_producao_v3.py     # v3 (aprimorada)
```

### 3. Testes

```powershell
pytest -v                       # todas as suítes: 14 passam, 4 falham (falhas esperadas da v1 e da v2)
pytest versao_inicial -v        # v1: 1 passou, 2 falharam (reproduz a Seção 03)
pytest test_incerteza.py -v     # v2: 1 passou, 2 falharam
pytest versao_aprimorada -v     # v3: 12 passaram
```

Pela interface do VSCode: ícone do frasco (**Testing**) → *Configure Python Tests* → *pytest* → diretório raiz `.` → *Run Tests*.

### 4. Comparação e gráficos

```powershell
python comparar_versoes.py
```

Gera `resultados/metricas.json`, `mapas_entropia.png`, `mapas_epistemica.png` e `cobertura_risco.png`.

## Ambiente em que os resultados foram obtidos

Windows 11, Python 3.15.2, numpy 2.5.5, scikit-learn 1.10.0, scipy 1.18.1, matplotlib 3.11.2, pytest 9.2.0.
Outras versões do scikit-learn podem gerar números um pouco diferentes; o relatório discute essa sensibilidade.
