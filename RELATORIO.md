# Relatório Técnico — Testes de Incerteza em Sistemas com Inteligência Artificial

**Aluno:** Pedro Carvalho  
**Disciplina:** Qualidade e Teste de Software  
**Professor:** Prof. MSc. Hugo Menezes Barra  
**Data:** 10/12/2026  
**Repositório:** https://github.com/PedroCarvalh0/trabalho-IA

---

## 1. Introdução e objetivo

Em sistemas críticos baseados em Aprendizado de Máquina (crédito, triagem médica, fraude), um modelo que acerta 95% das vezes mas erra com 99,9% de convicção nos 5% restantes é um risco operacional grave. O objetivo deste trabalho foi:

1. Implementar o laboratório da apostila: um classificador com quantificação de incerteza e abstenção automática (*Human-in-the-Loop*).
2. Executar a suíte de testes da apostila e **reproduzir** a falha de "falso consenso" em dados fora da distribuição (*Out-of-Distribution*, OOD).
3. Validar a correção arquitetural proposta pela apostila.
4. Analisar os resultados, tirar conclusões e propor melhorias.

## 2. Fundamentação resumida

| Conceito | Fórmula / definição | Papel no teste |
|---|---|---|
| Consenso do comitê | `p_média = (1/M) Σ p_m(y|x)` | Decisão final do sistema |
| Entropia preditiva (incerteza total) | `H = −Σ p_média · ln p_média`, entre 0 e ln 2 ≈ 0,693 | Critério de abstenção: `H > τ` (τ = 0,45) |
| Variância epistêmica | `(1/C) Σ_c Var_m[p_m(y=c|x)]` | Mede a divergência entre os modelos; deve crescer fora da distribuição |
| Informação mútua (BALD) | `H(média) − média(H_m)` | Medida alternativa da incerteza epistêmica |
| ECE | Média ponderada de `|acurácia − confiança|` por faixa | A confiança declarada é honesta? |
| Brier Score | Erro quadrático entre probabilidade e rótulo *one-hot* | Qualidade probabilística global |
| Cobertura × risco | Fração decidida automaticamente × taxa de erro nessas decisões | Custo-benefício do limiar τ |

A **incerteza aleatória** (ruído e sobreposição de classes) é irredutível e aparece como entropia alta com baixa divergência entre os modelos. A **incerteza epistêmica** (falta de dados naquela região) é redutível e aparece como divergência entre os modelos do comitê.

## 3. Metodologia

### 3.1 Ambiente

Windows 11 · Python 3.15.2 · numpy 2.5.5 · scikit-learn 1.10.0 · scipy 1.18.1 · matplotlib 3.11.2 · pytest 9.2.0 · VSCode com ambiente virtual `.venv`.

### 3.2 Dados

- **Treino:** `make_moons(n_samples=600, noise=0.15, random_state=42)`. Classe 0 = baixo risco/aprovado, classe 1 = alto risco/negado.
- **Teste em distribuição:** `make_moons(600, noise=0.15, random_state=7)`, um conjunto novo que o modelo não viu.
- **Teste OOD:** 300 pontos aleatórios num anel de raio 6 a 20 em volta dos dados.
- **Pontos fixos da apostila:** cliente padrão `[0.1, 0.2]`, fronteira `[0.5, 0.25]`, anômalo `[8.5, −6.0]`, além dos pontos usados nos três testes.

### 3.3 Versões avaliadas

| Versão | Arquivo | Ativação | Comitê | L2 (alpha) | Âncoras OOD |
|---|---|---|---|---|---|
| **v1 Inicial** | `versao_inicial/model_ensemble_v1.py` | ReLU | Homogêneo (5× (32,32)) | 0,0001 | Não |
| **v2 Apostila** | `model_ensemble.py` (cópia literal do Passo 2) | tanh | Heterogêneo | 0,5 – 1,2 | 300 pontos em [−20, 20], sem filtro |
| **v3 Aprimorada** | `versao_aprimorada/model_ensemble_v3.py` | tanh | Heterogêneo | 0,01 – 0,03 | 300 pontos em [−20, 20], **apenas a mais de 1,5 de distância dos dados reais** |

### 3.4 Testes

- **Suíte da apostila (3 testes)**, aplicada às três versões:
  1. `test_baixa_incerteza_em_dados_conhecidos`: H < 0,25 e sem abstenção em `[0,0]` e `[1,0.5]`.
  2. `test_alta_incerteza_e_abstencao_em_dados_ood`: abstenção em `[10,10]` e `[−8,12]`.
  3. `test_consistencia_incerteza_epistemica`: variância em `[15,−15]` maior que em `[0.2,0.1]`.
- **Suíte estendida (9 testes, só na v3):** cenários da simulação, acurácia ≥ 97%, ECE e Brier < 0,05, abstenção OOD ≥ 95% e em distribuição ≤ 10%, BALD OOD > 2× BALD em distribuição, monotonicidade da predição seletiva e **robustez a 3 sementes aleatórias**.

## 4. Passo a passo do código

1. **Ambiente** (Passo 1): `python -m venv .venv`, ativação e `pip install -r requirements.txt`.
2. **Motor** (Passo 2), `model_ensemble.py`:
   - O `__init__` cria M = 5 `MLPClassifier` com arquiteturas e alphas diferentes.
   - O `fit` sorteia N/2 pontos-âncora em [−20, 20]². Cada modelo recebe rótulos aleatórios **diferentes** para as âncoras (*Outlier Exposure*) e é treinado em dados reais + âncoras.
   - O `predict_with_uncertainty` empilha as probabilidades num tensor (M, N, C) e calcula: média → entropia → variância entre modelos → `argmax` → `abstain = H > τ`.
3. **Simulação** (Passo 3), `sim_producao.py`: treina e imprime as probabilidades, a entropia, a divergência e a ação para os três perfis de cliente.
4. **Quality Gates** (Passo 4), `test_incerteza.py`: uma *fixture* `scope="module"` treina o sistema uma vez e os três testes verificam as invariantes estatísticas.
5. **Execução** (Passo 5): `pytest -v` no terminal ou pela aba *Testing* do VSCode.
6. **Além da apostila:**
   - `metricas.py` implementa BALD, ECE, Brier e a curva cobertura × risco.
   - `versao_inicial/` reproduz a falha da Seção 03.
   - `versao_aprimorada/` contém a correção proposta.
   - `comparar_versoes.py` gera as tabelas e os gráficos deste relatório.

## 5. Resultados

As saídas completas do terminal estão em `resultados/`: `saida_pytest_completo.txt`, `saida_sim_producao_*.txt`, `saida_comparar_versoes.txt` e `metricas.json`.

### 5.1 v1 Inicial (ReLU): reprodução da Seção 03

```
versao_inicial/test_incerteza_v1.py::test_baixa_incerteza_em_dados_conhecidos PASSED
versao_inicial/test_incerteza_v1.py::test_alta_incerteza_e_abstencao_em_dados_ood FAILED
E   AssertionError: FALHA DE SEGURANÇA: Resposta automática para dado anômalo!
E   where np.False_ = np.all(array([False, False]))
versao_inicial/test_incerteza_v1.py::test_consistencia_incerteza_epistemica FAILED
E   AssertionError: Incerteza epistêmica não aumentou fora da distribuição.
E   assert np.float64(0.0) > np.float64(3.2621070556747096e-07)
========================= 2 failed, 1 passed =========================
```

O resultado é **idêntico ao da apostila**, em todos os dígitos (`3.2621070556747096e-07`). No ponto `[15, −15]`, os 5 modelos deram probabilidade 1,0000 para a classe 1: variância 0 e entropia 0. É o **falso consenso**: o comitê concorda 100% numa resposta para a qual não tem nenhuma evidência. O cliente anômalo `[8.5, −6.0]` também recebeu **decisão automática** com p = 1,00.

No anel OOD de 300 pontos, a v1 decidiu sozinha em **92%** dos casos, com confiança média de **97,3%**.

### 5.2 v2 "Corrigida" da apostila: a correção não se reproduziu

```
test_incerteza.py::test_baixa_incerteza_em_dados_conhecidos FAILED
E   AssertionError: Entropia alta demais para dados conhecidos!
E   where np.False_ = np.all(array([0.44822216, 0.47630428]) < 0.25)
test_incerteza.py::test_alta_incerteza_e_abstencao_em_dados_ood PASSED
test_incerteza.py::test_consistencia_incerteza_epistemica FAILED
E   AssertionError: Incerteza epistêmica não aumentou fora da distribuição.
E   assert np.float64(0.0036386426982212543) > np.float64(0.022871344237489082)
========================= 2 failed, 1 passed =========================
```

Simulação de produção da v2 (`python sim_producao.py`):

| Cenário | P[classe 0, classe 1] | Entropia | Divergência | Ação |
|---|---|---|---|---|
| Cliente Padrão | [0.31, 0.69] | 0,6158 | 0,0396 | REVISÃO HUMANA ⚠️ |
| Cliente Fronteira | [0.52, 0.48] | 0,6927 | 0,0004 | REVISÃO HUMANA ✅ |
| Cliente Anômalo | [0.50, 0.50] | 0,6931 | 0,0142 | REVISÃO HUMANA ✅ |

A v2 resolveu o problema de segurança (99,3% dos OOD vão para um humano), mas **criou dois outros**:

- **Teste 1 (custo operacional).** Mesmo clientes claramente conhecidos ficam com entropia entre 0,45 e 0,62, e **21,5%** de todos os casos normais vão para revisão humana. Isso equivale a quase 5× mais trabalho manual do que na v3 (4,5%). A acurácia caiu de 99,5% para 94,7%, e o ECE (0,067) e o Brier (0,089) pioraram muito.
- **Teste 3 (semântica da métrica).** A variância **dentro** da distribuição (0,0229) ficou 6× maior que **fora** dela (0,0036). A métrica epistêmica deixou de significar "não conheço esta região".

### 5.3 v3 Aprimorada: todos os testes passam

```
versao_aprimorada/test_incerteza_v3.py::test_baixa_incerteza_em_dados_conhecidos PASSED
versao_aprimorada/test_incerteza_v3.py::test_alta_incerteza_e_abstencao_em_dados_ood PASSED
versao_aprimorada/test_incerteza_v3.py::test_consistencia_incerteza_epistemica PASSED
versao_aprimorada/test_incerteza_v3.py::test_cenarios_da_simulacao PASSED
versao_aprimorada/test_incerteza_v3.py::test_acuracia_em_dados_novos PASSED
versao_aprimorada/test_incerteza_v3.py::test_calibracao_ece_e_brier PASSED
versao_aprimorada/test_incerteza_v3.py::test_taxa_de_abstencao_ood_e_in_distribution PASSED
versao_aprimorada/test_incerteza_v3.py::test_informacao_mutua_bald_maior_fora_da_distribuicao PASSED
versao_aprimorada/test_incerteza_v3.py::test_predicao_seletiva_reduz_risco PASSED
versao_aprimorada/test_incerteza_v3.py::test_robustez_a_semente[1] PASSED
versao_aprimorada/test_incerteza_v3.py::test_robustez_a_semente[2] PASSED
versao_aprimorada/test_incerteza_v3.py::test_robustez_a_semente[3] PASSED
============================= 12 passed =============================
```

| Cenário | P[classe 0, classe 1] | Entropia | Divergência | Ação |
|---|---|---|---|---|
| Cliente Padrão | [0.03, 0.97] | 0,1345 | 0,0001 | DECISÃO AUTOMÁTICA ✅ |
| Cliente Fronteira | [0.53, 0.47] | 0,6912 | 0,0001 | REVISÃO HUMANA ✅ (aleatória) |
| Cliente Anômalo | [0.53, 0.47] | 0,6918 | 0,0269 | REVISÃO HUMANA ✅ (epistêmica) |

Este é exatamente o comportamento descrito na Seção 02 da apostila. O cliente de fronteira e o anômalo têm a mesma entropia (≈ 0,69), mas a divergência separa as duas causas: **0,0001** na fronteira (ruído: todos os modelos concordam que é 50/50) contra **0,0269** no anômalo (ignorância: os modelos discordam entre si), ou seja, 270× maior.

### 5.4 Comparação consolidada

| Métrica | v1 Inicial | v2 Apostila | v3 Aprimorada |
|---|---|---|---|
| Testes da apostila | 1/3 | 1/3 | **3/3** |
| Acurácia (teste em distribuição) | 99,5% | 94,7% | **99,5%** |
| ECE | 0,012 | 0,067 | 0,027 |
| Brier | 0,011 | 0,089 | 0,015 |
| Cobertura automática (τ = 0,45) | 97,7% | 78,5% | **95,5%** |
| Risco (erros nas decisões automáticas) | 1 em 586 | 2 em 471 | **1 em 573** |
| Erros enviados à revisão humana | 2 de 3 | 30 de 32 | 2 de 3 |
| Abstenção em OOD (anel) | **8,0%** ❌ | 99,3% | **99,7%** |
| Confiança média em OOD | **97,3%** ❌ | 56,3% | 59,1% |
| BALD médio, em distribuição → OOD | 0,0009 → 0,048 | 0,023 → 0,036 (só 1,6×) | 0,0022 → 0,060 (**27×**) |

**Entropia preditiva no plano** (círculo = padrão, quadrado = fronteira, X = anômalo, estrela = `[15,−15]`):

![Mapas de entropia](resultados/mapas_entropia.png)

**Variância epistêmica no plano:**

![Mapas de variância epistêmica](resultados/mapas_epistemica.png)

**Predição seletiva (cobertura × risco):**

![Cobertura × risco](resultados/cobertura_risco.png)

Leitura dos gráficos:

- **v1:** a entropia é zero (roxo escuro) em quase todo o plano. A ReLU estende os hiperplanos ao infinito e o modelo "tem certeza" em regiões onde nunca viu dados. Só há incerteza em faixas estreitas que prolongam a fronteira de decisão.
- **v2:** a entropia é alta em todo o espaço vazio, que é o comportamento correto. Porém a região de baixa entropia ao redor das luas é pequena e "borrada", o que gera abstenção excessiva em dados conhecidos.
- **v3:** a entropia é alta no espaço vazio **e** a região de confiança acompanha nitidamente o formato das luas.

## 6. Análise de causa raiz

### 6.1 Por que a v1 falhou (confirma a apostila)

1. **ReLU sem limite superior:** longe dos dados, os *logits* crescem linearmente e o softmax satura em 1,0 exato. A variância chega a 0,0 em `float64`.
2. **Viés indutivo compartilhado:** cinco redes idênticas, que só diferem pela semente, aprendem fronteiras quase iguais e as estendem na mesma direção.
3. **Sem *Outlier Exposure*:** nada no treino ensina o modelo a ficar inseguro fora da região observada.

### 6.2 Por que a v2 não passou (descoberta deste trabalho)

Os fatores foram isolados experimentalmente com uma busca em grade (alpha × quantidade de âncoras × filtro de distância):

| Configuração | Teste 1 | Teste 2 | Teste 3 | Acurácia |
|---|---|---|---|---|
| alphas da apostila (0,5–1,2), âncoras filtradas | ❌ | ✅ | ❌ | 90,2% |
| alpha 0,01, âncoras **sem** filtro | ✅ | ✅ | ❌/✅ (depende da semente) | 99,2% |
| alpha 0,01, âncoras **com** filtro (v3) | ✅ | ✅ | ✅ (todas as sementes testadas) | 99,5% |

1. **L2 excessiva causa subajuste.** Com alpha entre 0,5 e 1,2, os pesos são tão penalizados que as redes não conseguem modelar a curvatura das luas. Dois modelos do comitê ficaram com apenas 88% de acurácia no treino. A probabilidade nunca chega perto de 0 ou 1, e a entropia de casos fáceis passa de 0,25. Foi isso que fez o **teste 1** falhar.
2. **Âncoras contaminam os dados reais.** O sorteio uniforme em [−20, 20]² coloca algumas âncoras *em cima* das luas, com rótulo aleatório diferente em cada modelo. Isso injeta **ruído de rótulo dentro da distribuição**, e os modelos discordam justamente onde deveriam concordar. A variância "dentro" subiu para 0,023.
3. **Rótulos aleatórios iid geram consenso em 0,5, não divergência.** No espaço vazio, cada rede aprende algo próximo da média local de rótulos aleatórios (≈ 0,5). As cinco redes acabam **concordando** que a resposta é 50/50. A entropia sobe (bom para o teste 2), mas a variância fica baixa (0,0036 em `[15,−15]`). Somado ao item 2, isso fez o **teste 3** falhar.
4. **Sensibilidade ao ambiente.** A v1 reproduziu os números da apostila exatamente, mas a v2 não. Isso indica que a validação original da v2 foi feita com outra versão de biblioteca ou de sementes, e que a configuração passa "no limite". É o comportamento típico de um *flaky test* em ML: um invariante que depende da sorte na inicialização.

### 6.3 O que a v3 mudou

- A **L2 foi reduzida para 0,01–0,03**, ainda variando entre os modelos: o modelo consegue ser confiante onde há evidência.
- As **âncoras são filtradas** para ficar a mais de 1,5 de distância de qualquer ponto de treino (consulta com `cKDTree`): a *Outlier Exposure* atua apenas onde não há dados.
- O **teste de robustez com várias sementes** foi incorporado à suíte para evitar que o Quality Gate passe por sorte.

## 7. Conclusões

1. **Acurácia não basta como critério de qualidade em IA.** A v1 tem a melhor acurácia e o melhor ECE em dados conhecidos (99,5%; 0,012), mas é a **mais perigosa**: libera automaticamente 92% dos casos anômalos com 97% de confiança. Testes tradicionais de desempenho jamais detectariam isso; apenas testes de **incerteza em OOD** detectam.
2. **Os testes da apostila funcionaram como Quality Gates.** Eles barraram a v1 (risco de segurança) e também a v2 (custo operacional e métrica epistêmica sem significado). Em um pipeline de MLOps, nenhuma das duas teria ido para produção.
3. **Toda correção arquitetural precisa ser testada de novo.** A "correção" da v2 trocou um risco por outro: de "nunca pede ajuda" passou a "pede ajuda demais" (21,5% dos casos normais). Uma correção de segurança pode degradar o negócio e precisa de testes nos dois sentidos (OOD **e** em distribuição).
4. **Entropia e variância são complementares.** A entropia diz *se* o sistema deve abster-se. A variância (ou BALD) diz *por quê*. Na v3, fronteira e anômalo têm a mesma entropia, mas a divergência difere 270×, o que permite rotear o caso para a equipe certa: análise de ambiguidade ou investigação de fraude/erro de digitação.
5. **Testes de ML precisam de robustez estatística.** Um único treino com uma única semente pode passar ou falhar por acaso. Testar várias sementes e usar conjuntos de avaliação (anel OOD com 300 pontos, 600 pontos de teste) em vez de 1 ou 2 pontos isolados torna o Quality Gate confiável.
6. **A predição seletiva funciona.** Com τ = 0,45, a v3 decide sozinha 95,5% dos casos, com apenas 1 erro em 573 decisões automáticas. Dois dos três erros do modelo foram capturados pela revisão humana.

## 8. O que poderia ser feito (trabalhos futuros)

- **Detecção OOD explícita** como segunda barreira, independente da entropia: distância de Mahalanobis, *Isolation Forest* ou densidade (KDE) no espaço de entrada. Ela abstém se o ponto estiver longe dos dados de treino, mesmo que o comitê esteja confiante.
- **Limiar duplo:** abster se `H > τ_H` **ou** `Var > τ_V`. Isso separa a fila de "casos ambíguos" da fila de "casos inéditos".
- **Calibração pós-treino** (*temperature scaling* ou regressão isotônica) num conjunto de validação, além de definir τ a partir de uma **meta de risco de negócio** (por exemplo, "risco ≤ 0,5% com a maior cobertura possível") em vez de um valor fixo.
- **Outros estimadores de incerteza** para comparação: MC Dropout, redes Bayesianas, *Deep Ensembles* com *bootstrap* dos dados, *Evidential Deep Learning* e **predição conformal** (que dá garantias estatísticas de cobertura).
- **Âncoras mais inteligentes:** amostrar com densidade maior perto da borda dos dados, onde a extrapolação começa, ou usar rótulos-âncora com "prior aleatório" coerente por modelo (cada modelo extrapola com confiança, mas em direções diferentes), aumentando a divergência em OOD.
- **Testes de *data drift*** em produção: monitorar a distribuição de entropia e variância ao longo do tempo (testes KS, PSI) e disparar retreinamento.
- **Dados reais e de maior dimensão:** `make_moons` é 2D. Em problemas com dezenas de atributos, o espaço vazio é muito maior e o sorteio uniforme de âncoras deixa de ser viável.
- **Integração em CI/CD:** rodar `pytest` num GitHub Actions a cada alteração do modelo, publicando métricas (ECE, abstenção OOD, cobertura × risco) como artefatos do build.

## 9. Referências

- BARRA, H. M. *Testes de Incerteza em Sistemas com Inteligência Artificial*. Apostila técnica, Qualidade e Teste de Software.
- HEIN, M.; ANDRIUSHCHENKO, M.; BITTERWOLF, J. Why ReLU networks yield high-confidence predictions far away from the training data and how to mitigate the problem. *CVPR*, 2019.
- LAKSHMINARAYANAN, B.; PRITZEL, A.; BLUNDELL, C. Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. *NeurIPS*, 2017.
- HENDRYCKS, D.; MAZEIKA, M.; DIETTERICH, T. Deep Anomaly Detection with Outlier Exposure. *ICLR*, 2019.
- GUO, C. et al. On Calibration of Modern Neural Networks. *ICML*, 2017.
- GEIFMAN, Y.; EL-YANIV, R. Selective Classification for Deep Neural Networks. *NeurIPS*, 2017.
- HOULSBY, N. et al. Bayesian Active Learning for Classification and Preference Learning (BALD). *arXiv:1112.5745*, 2011.
