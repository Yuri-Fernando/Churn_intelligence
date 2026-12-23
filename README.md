# 📉 Churn Intelligence Pipeline — de dados comportamentais a previsão de churn, segmentação e decisão de retenção

### Python · pandas · scikit-learn · SHAP · MLflow · FastAPI · Streamlit · sentence-transformers (RAG) · PySpark · Docker · GitHub Actions

[![ci](https://github.com/Yuri-Fernando/Churn_intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuri-Fernando/Churn_intelligence/actions/workflows/ci.yml) ![python](https://img.shields.io/badge/python-3-4a5563) ![dom%C3%ADnio](https://img.shields.io/badge/dom%C3%ADnio-Customer%20Intelligence-2a78d6) ![licen%C3%A7a](https://img.shields.io/badge/licen%C3%A7a-n%C3%A3o%20definida-4a5563)

## Status

🟢 **Concluído — Projeto de portfólio / Pesquisa Aplicada em AI & Customer Intelligence**

Pipeline completo de **Churn Intelligence** desenvolvido para simular uma arquitetura moderna de **Customer Data Platform (CDP)**, transformando dados comportamentais em previsões de churn, segmentação dinâmica, decisões de retenção e insights explicáveis.

O sistema integra **Data Science, Machine Learning, agentes cognitivos, RAG, APIs, streaming, observabilidade, fairness e governança**, formando um fluxo completo entre dados brutos, predição e decisão.

---

## Descrição / Contexto

O problema central abordado é:

> **Como identificar antecipadamente que um usuário pode abandonar um serviço e determinar qual ação de retenção é mais adequada?**

O pipeline responde a essa questão em múltiplas camadas:

```mermaid
flowchart TB
    subgraph ml["Modelagem"]
        direction LR
        d["Dados de comportamento"] --> fe["Feature Engineering"] --> cp["Churn Prediction"] --> sg["Segmentação"]
    end
    subgraph dec["Decisão"]
        direction LR
        dl["Decision Layer"] --> ag["Agentes cognitivos"] --> rag["RAG + Explicabilidade"]
    end
    subgraph ent["Entrega"]
        direction LR
        api["API / Streaming"] --> db["Dashboard + Observabilidade"] --> gov["Governança / Fairness"]
    end
    ml --> dec
    dec --> ent
```

---

## 🎯 Objetivo

Construir uma arquitetura capaz de:

- Processar dados comportamentais;
- Criar features orientadas a comportamento;
- Estimar risco de churn;
- Explicar as predições;
- Segmentar usuários dinamicamente;
- Associar ações de retenção;
- Utilizar agentes para casos ambíguos;
- Gerar explicações contextuais com RAG;
- Validar decisões com auditoria;
- Expor predições via API;
- Processar eventos em tempo quase real;
- Rastrear experimentos;
- Avaliar fairness;
- Preparar o pipeline para evolução contínua.

---

## 🏗️ Arquitetura

```mermaid
flowchart TB
    ev["Evento do usuário"] --> fe["Feature Engineering"] --> cm["Churn Model"]
    cm --> sc["churn_score [0..1]"]
    sc -->|"score extremo"| fd["Final Decision"]
    sc -->|"score 0.4-0.7"| cog
    subgraph cog["Pipeline cognitivo"]
        direction LR
        an["AnalystAgent"] --> st["StrategyAgent"] --> rag["ChurnRAG"] --> au["AuditorAgent"]
    end
    cog --> fd
    fd --> mlf["MLflow"]
    fd --> api["FastAPI"]
    fd --> stl["Streamlit"]
    mlf --> lf["Langfuse"]
```

---

## 📦 Dataset

O projeto utiliza um dataset público de e-commerce com:

- **50.000 usuários**;
- **25 features**.

#### Demográficas

- Age;
- Gender;
- Country;
- City;
- Membership_Years.

#### Comportamentais

- Login_Frequency;
- Session_Duration_Avg;
- Pages_Per_Session.

#### Transacionais

- Total_Purchases;
- Average_Order_Value;
- Days_Since_Last_Purchase.

#### Engajamento

- Cart_Abandonment_Rate;
- Email_Open_Rate;
- Social_Media_Engagement_Score.

#### Target

```text
Churned
```

---

## ⚙️ Funcionamento — Pipeline Principal

```mermaid
flowchart TB
    subgraph mod["Modelagem"]
        direction LR
        s1["1. Dados brutos"] --> s2["2. Feature Engineering"] --> s3["3. Modelos de churn"]
        s3 --> s4["4. churn_score [0..1]"] --> s5["5. Segmentação KMeans"]
    end
    subgraph cog["Decisão cognitiva"]
        direction LR
        s6["6. Política de decisão"] --> s7["7. Filtro cognitivo"] --> s8["8. AnalystAgent"]
        s8 --> s9["9. StrategyAgent"] --> s10["10. ChurnRAG"] --> s11["11. AuditorAgent"]
    end
    subgraph obs["Entrega e observabilidade"]
        direction LR
        s12["12. API / Streaming"] --> s13["13. MLflow / Langfuse"] --> s14["14. Dashboard"]
    end
    mod --> cog
    cog --> obs
```

---

## 1. Engenharia de Features + Modelos de Churn

A primeira camada transforma dados brutos em variáveis comportamentais capazes de representar dinâmica de uso.

#### Features principais

| Feature | Descrição |
|---|---|
| `recency_days` | Dias desde a última interação |
| `frequency` | Frequência de logins |
| `avg_session_duration` | Duração média das sessões |
| `intensity` | Páginas por sessão |
| `engagement_trend` | Tendência de crescimento ou queda do uso |
| Variáveis categóricas | Gender, Country, City, Payment_Method, Signup_Quarter |

#### Modelos

| Modelo | Papel |
|---|---|
| `LogisticRegression` | Baseline linear |
| `RandomForestClassifier` | Modelo principal para inferência online |
| `GradientBoostingClassifier` | Modelo alternativo |

O Random Forest é salvo em:

```text
models/rf_model.pkl
```

#### Métricas

- ROC-AUC;
- Precision;
- Recall.

#### Explainability

O pipeline utiliza **SHAP** para analisar a influência das features nas previsões.

---

## 2. Segmentação Dinâmica

Após calcular o `churn_score`, os usuários são agrupados em quatro segmentos utilizando **KMeans**.

| Segmento | Perfil | Ação |
|---|---|---|
| `engaged` | Alta frequência e baixo risco | `recommend_new_product` |
| `occasional` | Uso moderado | `engagement_campaign` |
| `at_risk` | Queda de frequência e alta recência | `offer_discount` |
| `inactive` | Sem interação recente | `reengagement_email` |

A nomenclatura dos clusters é definida a partir do nível médio de risco de churn.

#### Fallback baseado em regras

Também existe uma estratégia baseada em regras para classificar usuários como `at_risk` quando:

```text
recency > 60 dias
OU
frequency < 5 logins
```

---

## 3. Política de Retenção

O `RetentionAgent` aplica o modelo de churn aos usuários e associa uma ação de retenção.

A política utiliza faixas de score:

```mermaid
flowchart LR
    sc["churn_score"] -->|"abaixo de 0.3"| r["recommendation"]
    sc -->|"de 0.3 a 0.7"| n["sem ação direta"]
    sc -->|"acima de 0.7"| o["offer_discount"]
```

Essa camada separa a **predição** da **decisão**, permitindo evoluir a política independentemente do modelo.

---

## 4. Camada Cognitiva

Os usuários que entram na **zona de incerteza** passam por uma camada adicional de análise.

```mermaid
flowchart LR
    sc["churn_score"] -->|"abaixo de 0.4"| d1["Decisão direta"]
    sc -->|"de 0.4 a 0.7"| pc["Pipeline cognitivo"]
    sc -->|"acima de 0.7"| d2["Decisão direta"]
```

A lógica evita utilizar agentes e RAG em situações onde a decisão já é considerada clara pelo score.

---

## Agentes Cognitivos

### AnalystAgent

Responsável por interpretar:

- `churn_score`;
- Features;
- Contexto recuperado;
- Sinais comportamentais.

Retorna:

- Nível de risco;
- Features relevantes;
- Resumo textual.

---

### StrategyAgent

Recebe a análise do AnalystAgent e a ação base do modelo.

Responsável por:

- Interpretar o nível de risco;
- Cruzar o resultado com regras de negócio;
- Definir a ação final;
- Produzir raciocínio auditável.

Exemplo:

```mermaid
flowchart LR
    r["Nível de risco"] -->|"alto"| a["offer_discount"]
    r -->|"médio"| m["engagement_campaign"]
    r -->|"baixo"| b["mantém ação base"]
```

---

### ChurnRAG

O módulo RAG recupera informações relevantes de uma base de conhecimento formada por:

- Regras de retenção;
- Playbooks;
- Contextos de negócio.

A recuperação utiliza similaridade vetorial com embeddings gerados por **sentence-transformers**.

Quando `OPENAI_API_KEY` está configurada, o sistema pode utilizar **GPT-4o-mini** para gerar a explicação narrativa.

Exemplo conceitual:

```mermaid
flowchart LR
    q["Usuário apresenta<br/>queda de frequência"] --> rag["RAG recupera<br/>playbook relevante"]
    rag --> llm["LLM interpreta<br/>o contexto"] --> ex["Explicação narrativa"]
```

---

### AuditorAgent

Responsável por validar a consistência da decisão.

Recebe:

- Score;
- Analysis;
- Strategy;
- Contexto RAG.

Verifica possíveis inconsistências entre o risco estimado e a ação selecionada.

Retorna:

```text
status = ok
ou
status = review
```

Também gera uma lista de flags quando identifica inconsistências.

---

## 5. API de Predição Online

O pipeline é disponibilizado através de serviços HTTP.

### API principal

```text
Porta: 8000
```

#### Endpoints

| Método | Endpoint | Descrição |
|---|---|---|
| GET | `/health` | Estado do serviço |
| POST | `/predict` | Predição individual |
| POST | `/batch` | Predição em lote |

### Servidor de eventos raw

```text
Porta: 8001
```

Endpoint:

```text
POST /score
```

Recebe eventos brutos, executa o feature builder e retorna a predição.

#### Feature Builder

Transforma eventos brutos em features compatíveis com o modelo.

Exemplos de entrada:

```json
{
  "days_since_last_purchase": 30,
  "login_frequency": 5,
  "session_duration": 8.5
}
```

#### Validação

Utiliza **Pydantic v2** para validação dos inputs e outputs.

---

## 6. Privacidade e Ethical AI

O projeto possui uma camada específica para privacidade e análise de fairness.

### Pseudonimização

`Customer_ID` é substituído por:

```text
u_ + SHA-256 truncado
```

com 16 caracteres.

### Minimização de Dados

São removidas colunas de PII direta, incluindo:

- Email;
- Phone;
- Name;
- CPF.

### Generalização

A idade exata é transformada em faixas:

```text
<18
18-24
25-34
35-44
45-59
60+
```

### Fairness

O pipeline compara taxas de churn entre grupos sensíveis:

- Gender;
- Country.

É gerado alerta quando a disparidade ultrapassa o threshold definido de **15 pontos percentuais**.

---

## 7. MLflow

O **MLflow** é utilizado para rastrear experimentos.

Cada execução pode registrar:

- ROC-AUC;
- Precision;
- Recall;
- Média dos scores;
- Desvio dos scores;
- Quantidade de usuários de alto risco;
- Parâmetros da execução.

Isso permite comparar diferentes experimentos e manter histórico de modelos e resultados.

---

## 8. Streaming

O sistema possui um processador de eventos em:

```text
src/streaming/event_processor.py
```

O fluxo utiliza arquitetura produtor/consumidor:

```mermaid
flowchart TB
    subgraph R1[" "]
        direction LR
        p["Producer"] --> q["queue.Queue"] --> c["Consumer"] --> fb["Feature Building"]
    end
    subgraph R2[" "]
        direction LR
        pr["Prediction"] --> sg["Segmentation"] --> m["Metrics"]
    end
    R1 --> R2
    style R1 fill:none,stroke:none
    style R2 fill:none,stroke:none
```

O componente simula a chegada de eventos em tempo quase real e calcula:

- Latência média;
- P95;
- Latência máxima;
- Throughput em eventos por segundo.

---

## 8b. Processamento Distribuído + Streaming Assíncrono (V2)

Estende a Fase 1 (feature engineering) e a Fase 8 (streaming) com uma camada de execução
alternativa, preparada para volumes maiores e I/O real de produção. A V1 (pandas +
threading) permanece intacta; a V2 é aditiva.

**`src/features/build_features_spark_v2.py`** reimplementa `build_features.py` com a
DataFrame API do **PySpark**: mesma lógica de negócio (recência, frequência, intensidade,
target de churn), mas com leitura particionada do CSV, encoding categórico distribuído
(`dense_rank` via window function no lugar de `pd.factorize`), imputação de nulos com
mediana aproximada por partição e escrita em parquet particionado. Inclui
`feature_summary()`, uma agregação distribuída (`groupBy` + `avg`/`count`) de exemplo.

**`src/streaming/event_processor_async_v2.py`** reimplementa `event_processor.py` com
**asyncio**: em vez de uma única thread consumidora sobre `queue.Queue`, N corrotinas
(`AsyncStreamProcessor(n_workers=...)`) consomem concorrentemente de uma `asyncio.Queue`,
delegando a inferência (bloqueante) para uma thread via `asyncio.to_thread`. Mantém o mesmo
contrato de `UserEvent`/`ProcessedEvent` e a mesma lógica score → segmento → ação da V1.

`notebooks/spark_async_v2.ipynb` demonstra as duas partes lado a lado, incluindo um
benchmark simples V1 (threading, 1 worker) vs V2 (asyncio, N workers) sob a mesma carga de
eventos sintéticos. `requirements_v2.txt` estende `requirements.txt` com `pyspark`.

---

## 8c. Robustness Testing (V3)

Teste de robustez do modelo de churn no estilo **empresarial** — não FGSM
acadêmico. Modela a pergunta: *se `tenure: 14→15`, `tickets: 5→4`,
`usage: 120→125` já muda a probabilidade de churn de 0.82 para 0.39, a
fronteira de decisão é confiável?*

`src/robustness/`:

- `perturbation.py` — `feature_perturbation` (swing de probabilidade e
  decision-flip rate por delta) + `fragility_score` (resumo único: fração
  de decisões que mudam com ±1 unidade nas features-chave).
- `missing_data.py` — `missing_data_impact` / `missing_data_sweep`: simula
  features ausentes em inferência e mede o quanto a predição muda —
  ranqueia de quais features o modelo mais depende.
- `distribution_shift.py` — `covariate_shift` (queda de acurácia sob
  escala/offset controlado numa feature) + `psi` (Population Stability
  Index).
- `ood.py` — `OODDetector`: calibra limites por feature no treino e sinaliza
  entradas fora de distribuição (candidatas a decisão não-confiável).
- `report.py` — `robustness_report`: consolida tudo num **MODEL ROBUSTNESS
  REPORT** com nível de risco (LOW/MEDIUM/HIGH) e mitigações recomendadas.

`notebooks/robustness_testing_v3.ipynb` roda os quatro testes sobre o modelo
treinado em `features.csv`. 7 testes (`tests/test_robustness.py`).

O relatório alimenta o *robustness gate* do **Argus**
(`ml-platform/adversarial-evaluation/`) via o `ModelSecurityReport` do
**ThemisAI** (`core/adversarial_ml/`) — caso de uso de **robustness testing**
da trilha de AI Security do portfólio (ver também VisionGuard, Credit Score,
RL-PID-AGV).

---

## 9. Dashboard Executivo

O dashboard utiliza **Streamlit**.

Arquivo:

```text
src/dashboard/app.py
```

#### KPIs

- Taxa de churn;
- Percentual de alto risco;
- Score médio.

#### Visualizações

- Histograma de scores;
- Thresholds;
- Distribuição de segmentos;
- Box plot por segmento;
- Fairness por Gender;
- Fairness por Country;
- Feature importance do Random Forest;
- Distribuição das decisões dos agentes.

---

## 10. Experimentos

O notebook:

```text
notebooks/experiments.ipynb
```

realiza comparação sistemática dos modelos.

Inclui:

- Cross-validation 5-fold;
- GridSearchCV;
- Random Forest;
- Curvas ROC;
- Matriz de confusão;
- Registro dos experimentos no MLflow.

---

## 11. Benchmarks

O notebook:

```text
notebooks/benchmarks.ipynb
```

mede:

- Latência individual;
- P95;
- P99;
- Throughput batch;
- Pipeline cognitivo completo;
- Streaming processor.

O benchmark de predição individual utiliza **1000 execuções**, enquanto o streaming é avaliado com **100 eventos**.

---

## 12. Testes

O projeto possui **39 testes unitários**, cobrindo:

- Feature engineering;
- Modelos;
- Clustering;
- AnalystAgent;
- StrategyAgent;
- AuditorAgent;
- Política de ações;
- Recomendações;
- Feature builder online;
- Segmentação;
- API.

Todos os testes estão configurados para execução via `pytest`.

---

## 13. CI/CD

O pipeline GitHub Actions é executado em:

```text
push
Pull Request
```

Etapas principais:

```mermaid
flowchart LR
    gha["GitHub Actions"] --> f8["Flake8"] --> pt["Pytest"] --> cv["Coverage"] --> cc["Codecov"] --> dk["Docker Build"]
```

---

## 🧠 Inteligência / Modelos

| Modelo | Papel |
|---|---|
| `LogisticRegression` | Baseline linear |
| `RandomForestClassifier` | Modelo principal |
| `GradientBoostingClassifier` | Modelo alternativo |

Métricas:

- ROC-AUC;
- Precision;
- Recall.

Explainability:

- SHAP.

---

## 🧩 Segmentação

| Segmento | Perfil | Ação |
|---|---|---|
| `engaged` | Alta frequência, baixa recência | `recommend_new_product` |
| `occasional` | Uso moderado | `engagement_campaign` |
| `at_risk` | Queda de frequência, alta recência | `offer_discount` |
| `inactive` | Sem interação recente | `reengagement_email` |

---

## 🤖 Agentes

| Agente | Função |
|---|---|
| `AnalystAgent` | Interpreta score e features |
| `StrategyAgent` | Cruza análise com regras de negócio |
| `ChurnRAG` | Recupera contexto e gera explicação |
| `AuditorAgent` | Valida consistência da decisão |

O filtro cognitivo é aplicado somente em scores entre **0.4 e 0.7**.

---

## ⚖️ Ethical AI

| Princípio | Implementação |
|---|---|
| Pseudonimização | `Customer_ID` → SHA-256 truncado |
| Minimização | Remove Email, Phone, Name e CPF |
| Generalização | `Age` → faixa etária |
| Fairness | Análise por Gender e Country |

Threshold de alerta de disparidade:

```text
15 pontos percentuais
```

---

## 🛠️ Tecnologias

**Linguagem:** Python.

**Dados e ML:** pandas · NumPy · scikit-learn (`LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`, KMeans) · SHAP · joblib.

**RAG e agentes:** sentence-transformers (embeddings do ChurnRAG) · agentes cognitivos com fallback quando não há LLM configurado.

**APIs e apps:** FastAPI · Uvicorn · Pydantic · Streamlit · Plotly.

**MLOps e observabilidade:** MLflow · Langfuse (com fallback para logging local).

**Processamento distribuído (V2):** PySpark · asyncio.

**Infra e qualidade:** Docker · Docker Compose · templates Kubernetes/Kubeflow (referência) · pytest · pytest-cov · GitHub Actions.

Dependências: [`requirements.txt`](requirements.txt) e [`requirements_v2.txt`](requirements_v2.txt).

---

## 🖼️ Evidências

<p align="center"><a href="Captura%20de%20tela%202026-01-27%20165235.jpg"><img src="Captura%20de%20tela%202026-01-27%20165235.jpg" width="100%" alt="Captura de tela do projeto (27/01/2026)"></a><br><sub>Captura de tela do projeto (27/01/2026)</sub></p>
<p align="center"><a href="Captura%20de%20tela%202026-01-27%20165307.jpg"><img src="Captura%20de%20tela%202026-01-27%20165307.jpg" width="100%" alt="Captura de tela do projeto (27/01/2026)"></a><br><sub>Captura de tela do projeto (27/01/2026)</sub></p>

---

## 🚀 O que este projeto demonstra

- Engenharia de dados;
- Feature Engineering;
- Machine Learning;
- Churn Prediction;
- Customer Intelligence;
- KMeans;
- Explainable AI com SHAP;
- Agentic AI;
- Multi-Agent Systems;
- RAG;
- FastAPI;
- Streaming;
- MLflow;
- Langfuse;
- Streamlit;
- Ethical AI;
- Fairness Analysis;
- Privacy by Design;
- Docker;
- Kubernetes;
- CI/CD;
- Model Serving;
- Online Prediction;
- Arquitetura modular de ML.

---

## 🗺️ Roadmap — Fases do Projeto

| Fase | Status | Descrição |
|---|---|---|
| 1 | ✅ Completo | Engenharia de features + modelos + SHAP |
| 2 | ✅ Completo | KMeans + agentes + MLflow |
| 3 | ✅ Completo | RAG + agentes + auditoria |
| 4 | ✅ Completo | FastAPI + predição online |
| 5 | ✅ Completo | Pseudonimização + minimização + fairness |
| 6 | ✅ Completo | Docker + Docker Compose |
| 7 | 🔵 Referência | Templates Kubernetes |
| 8b | ✅ Completo (V2) | Processamento distribuído (PySpark) + streaming assíncrono (asyncio) |
| 8c | ✅ Completo (V3) | Robustness testing (perturbação de features, missing-data, distribution shift, OOD) |

---

## 🔮 Próximos Passos — Melhorias Futuras

- Monitoramento contínuo de drift;
- Model registry mais completo;
- Feature Store;
- Online learning;
- Novos modelos temporais;
- LSTM / Transformers para comportamento sequencial;
- Lead / Customer scoring avançado;
- A/B testing das ações de retenção;
- Causal inference;
- Uplift modeling;
- Integração com CRMs;
- Integração com sistemas de marketing;
- Orquestração de agentes mais avançada;
- Observabilidade distribuída;
- Deployment cloud;
- Pipeline Kubeflow completo;
- Monitoramento contínuo de fairness.

---

## ▶️ Como rodar localmente

### Instalar dependências

```bash
pip install -r requirements.txt
```

### Pipeline principal

```bash
jupyter notebook notebooks/main.ipynb
```

### Experimentos

```bash
jupyter notebook notebooks/experiments.ipynb
```

### Benchmarks

```bash
jupyter notebook notebooks/benchmarks.ipynb
```

### Dashboard

```bash
streamlit run src/dashboard/app.py
```

### API

```bash
uvicorn src.api.app:app --reload --port 8000
```

### Docker

```bash
docker compose -f docker/docker-compose.yml up --build
```

### Testes

```bash
pytest tests/ -v
```

### MLflow

```bash
mlflow ui --backend-store-uri sqlite:///notebooks/mlflow.db
```

---

## 🔑 Variáveis Opcionais

```bash
export OPENAI_API_KEY="sk-..."
export LANGFUSE_PUBLIC_KEY="pk-..."
export LANGFUSE_SECRET_KEY="sk-..."
```

Quando as credenciais do OpenAI não estão configuradas, o sistema utiliza fallback para geração baseada em template.

Quando as credenciais do Langfuse não estão configuradas, o sistema utiliza fallback para logging local.

---

## 🐳 Docker

A versão atual possui:

```text
docker/Dockerfile
docker/docker-compose.yml
```

O Compose executa:

| Serviço | Endereço |
|---|---|
| `churn-api` | FastAPI em `:8000` |
| `mlflow` | MLflow UI em `:5000` |

---

## ☸️ Kubernetes

A pasta `k8s/` contém templates de referência para execução em cluster:

```text
k8s/
├── deployment.yaml
├── service.yaml
└── kubeflow_pipeline.yaml
```

A camada Kubernetes é mantida como **referência de infraestrutura**, não como evidência de deployment produtivo.

---

## 📁 Estrutura do repositório

```text
Churn_intelligence/
├── src/
│   ├── features/           # build_features.py
│   ├── models/             # churn (Random Forest) e clustering
│   ├── segmentation/       # segmentação de usuários
│   ├── agents/             # retenção, analista, estratégia, auditor, personalização, AutoGen
│   ├── llm/                # RAG: retriever, generator, prompts/
│   ├── personalization/    # ações recomendadas
│   ├── privacy/            # anonimização e checagem de viés
│   ├── robustness/         # shift de distribuição, dados faltantes, OOD, perturbação
│   ├── evaluation/         # métricas, SHAP, observabilidade de LLM (Langfuse)
│   ├── api/                # FastAPI + schemas
│   ├── online_prediction/  # servidor de modelo e features online
│   ├── streaming/          # processamento de eventos
│   └── dashboard/          # app de visualização
├── data/                   # raw/ (dataset de e-commerce) · processed/ (features.csv)
├── models/                 # rf_model.pkl
├── notebooks/              # main, experimentos, benchmarks, robustez v3, Spark v2
├── tests/                  # features, modelos, agentes e API
├── scripts/                # ingestão de dados e geração de notebooks
├── docker/                 # Dockerfile · docker-compose.yml
├── k8s/                    # deployment, service, pipeline Kubeflow
├── .github/workflows/      # ci.yml
└── requirements.txt · requirements_v2.txt · teste.ipynb · LICENSE · README.md
```

Não versionado (ver [`.gitignore`](.gitignore)): rastreamento do MLflow (`mlruns/`, `mlflow.db`), `.env`, ambientes virtuais, caches Python e checkpoints de notebook.

---

## 🧱 Componentes Extras

| Componente | Status |
|---|---|
| LLM real | Graceful fallback |
| Langfuse | Graceful fallback |
| RAG com embeddings | Completo |
| Streaming | Completo |
| Streaming assíncrono (V2) | Completo — `event_processor_async_v2.py`, asyncio N workers |
| Feature engineering distribuído (V2) | Completo — `build_features_spark_v2.py`, PySpark |
| Robustness Testing (V3) | Completo — `src/robustness/` (perturbação, missing-data, shift, OOD, report) |
| Dashboard | Completo |
| Experiments | Completo |
| Benchmarks | Completo |
| Testes | Completo |
| CI/CD | Completo |

---

## ⚠️ Limitações

- O dataset utilizado é público e pode não representar todos os cenários reais de churn;
- O resultado do modelo depende das características e qualidade dos dados;
- As regras de retenção são específicas da implementação atual;
- Fairness é analisada com base nos grupos disponíveis no dataset;
- O pipeline cognitivo depende da disponibilidade dos modelos/serviços configurados;
- Kubernetes permanece como referência arquitetural;
- O sistema não constitui uma plataforma comercial completa de Customer Data Platform.

---

## Status

🟢 **Concluído**

O pipeline possui sua arquitetura principal implementada e validada, incluindo:

- ✅ Feature Engineering;
- ✅ Três modelos de churn;
- ✅ SHAP;
- ✅ KMeans;
- ✅ Segmentação dinâmica;
- ✅ RetentionAgent;
- ✅ AnalystAgent;
- ✅ StrategyAgent;
- ✅ ChurnRAG;
- ✅ AuditorAgent;
- ✅ FastAPI;
- ✅ Online Prediction;
- ✅ Streaming;
- ✅ Dashboard Streamlit;
- ✅ MLflow;
- ✅ Langfuse com fallback;
- ✅ Privacy layer;
- ✅ Fairness analysis;
- ✅ Docker;
- ✅ Docker Compose;
- ✅ 39 testes automatizados;
- ✅ GitHub Actions;
- ✅ Experimentos;
- ✅ Benchmarks.

A estrutura Kubernetes permanece como referência para evolução de infraestrutura.

---

## Contexto / Observações

Peça de portfólio e pesquisa aplicada, sem afiliação com empresa. Usa um dataset público de e-commerce (ver Dataset) e eventos sintéticos no streaming; os templates Kubernetes são referência de evolução de infraestrutura, não deploy em produção.

---

## 🤖 Autor

**Yuri Fernando Dubbern**

Engenharia Elétrica · Ciência da Computação · Inteligência Artificial ·
Sistemas Embarcados · Projeto de Hardware · Pesquisa e Desenvolvimento

[LinkedIn](https://www.linkedin.com/in/yuridubbern) · [GitHub](https://github.com/Yuri-Fernando) · [Lattes](http://lattes.cnpq.br/7151392692642166) · [Linktree](https://linktr.ee/yuri.f.dubbern)

---

## Licença

MIT — ver [LICENSE](LICENSE).
