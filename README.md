# PLUTO — Explainable AI for Industrial Quality Control

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=for-the-badge) ![SHAP](https://img.shields.io/badge/SHAP-5B4B8A?style=for-the-badge) ![Gradio](https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white) ![Ollama](https://img.shields.io/badge/Ollama-111111?style=for-the-badge&logo=ollama&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

[Versión en español](README.es.md)

PLUTO is an academic prototype that classifies industrial parts as **OK / NOK** from process variables and
explains each prediction. It combines a variational autoencoder (VAE) with a CatBoost classifier, native
CatBoost SHAP values and an optional local LLM served by Ollama, behind a Gradio interface.

It was developed in the Artificial Intelligence degree at the University of Santiago de Compostela (USC) as a
university project for a CTAG use case. PLUTO remains an academic prototype. The synthetic demo runs independently
of the industrial dataset and trained artifacts.

## 1. Project overview

| Question | Answer |
|---|---|
| Task | Binary classification of parts (OK / NOK) from process variables |
| Data | Anonymised industrial table, ~10 000 parts, 100 input variables, imbalanced towards NOK (about 76 % NOK in the hold-out) |
| Model | VAE features (reconstruction error + 12 latent dimensions) + CatBoost with native categoricals |
| Explanations | CatBoost native SHAP, aggregated and rendered in a table |
| Assistant | Optional local LLM (Ollama) that rewrites the prediction and SHAP table in natural language |
| Interface | Gradio, bound to `127.0.0.1`, no public share link |

## 2. Technology stack

Python · PyTorch (VAE) · CatBoost (classifier and SHAP) · pandas · scikit-learn · Gradio · Ollama (optional).

## 3. Application preview

The following screenshots show the original industrial application and its authorised, anonymised project data.
They are distinct from the optional synthetic demo described below.

### Industrial prediction · NOK

![Original PLUTO industrial application with an NOK prediction and CatBoost SHAP contributions](docs/assets/industrial-nok.webp)

### Batch prediction

![Original PLUTO industrial application showing batch predictions](docs/assets/industrial-batch.webp)

Select a row in the batch results to open that specific part's detail. PLUTO then calculates and displays that
part's SHAP contributions; the assistant can answer a question about the same selected part and its prediction.

### Selected part · prediction and SHAP detail

![Detail view for one selected industrial part, with its prediction and SHAP contributions](docs/assets/industrial-batch-detail.webp)

### Assistant · selected part interpretation

![PLUTO assistant discussing the prediction and SHAP contributions for an industrial part](docs/assets/industrial-assistant.png)

[Original application video, including batch processing and assistant](doc/AVP3/Dise%C3%B1o%20sin%20t%C3%ADtulo.mp4) · [Reproducible synthetic demo video](docs/assets/demo-walkthrough.webm)

The synthetic demo remains available as an independent alternative. It builds a small model from fictional data and
does not use the industrial model or assess industrial performance: [synthetic NOK example](docs/assets/demo-nok.png) ·
[synthetic OK example](docs/assets/demo-ok.png).

## 4. System architecture

```mermaid
flowchart LR
    Input["Process data<br/>CSV · Excel · form"] --> Validate["Gradio<br/>validate and fill defaults"]
    Validate --> Numeric["Numeric preprocessing<br/>impute and standardize"]
    Validate --> Category["Categorical preprocessing<br/>fill missing values and cast to text"]
    Numeric --> VAE["VAE<br/>latent means + reconstruction error"]
    Numeric --> Features["CatBoost feature set<br/>original + VAE features"]
    Category --> Features
    VAE --> Features
    Features --> Model["CatBoost<br/>P(NOK)"]
    Model --> Decision["Threshold decision<br/>NOK if P(NOK) ≥ threshold"]
    Model --> SHAP["Native CatBoost SHAP<br/>feature contributions"]
    Decision --> Result["Gradio<br/>prediction + SHAP table"]
    SHAP --> Result
    Result --> Context["LLM context<br/>prediction · threshold · SHAP"]
    Question["Gradio<br/>user question"] --> Context
    Context --> Ollama["Local Ollama<br/>optional interpretation"]
    Ollama --> Answer["Gradio<br/>natural-language response"]
```

| Module | Role |
|---|---|
| [`app/ui.py`](app/ui.py) | Gradio interface: form, file upload, batch prediction, assistant |
| [`utils/ml_engine.py`](utils/ml_engine.py) | Feature pipeline (imputation, scaling, VAE features) and prediction |
| [`utils/explainer.py`](utils/explainer.py) | SHAP values from CatBoost, aggregation and selection of the top contributions |
| [`utils/llm_client.py`](utils/llm_client.py) | Prompt construction and streaming client for a local Ollama server |
| [`utils/demo.py`](utils/demo.py) | Fictional data generator and small reproducible demo model |
| [`scripts/export_exp05_model.py`](scripts/export_exp05_model.py) | Training/export pipeline of the selected experiment (needs the authorised dataset) |
| [`data/raw/`](data/raw/) | Original anonymised CTAG dataset authorised for public inclusion |
| [`research/`](research) | The eleven experiments, notebooks and historical results |

## 5. Experimental results

Eleven approaches were compared on the same stratified 80/20 split (historical values in
[`research/evaluation/experiment_results.json`](research/evaluation/experiment_results.json)). **Exp_05, VAE + CatBoost,
was selected because it had the highest Recall on the OK class**, the criterion given priority in the project.

![Comparison of the eleven experiments](docs/assets/experiment_comparison.png)

| Metric (Exp_05, historical) | Value |
|---|---:|
| F1 weighted | 0.67 |
| F1 macro | 0.57 |
| F1 OK | 0.36 |
| F1 NOK | 0.77 |
| Recall OK | 0.39 |
| Recall NOK | 0.76 |

These are modest results and should be read as such:

- The OK class is the minority one, so the metrics for that class are the hardest. Exp_05 trades NOK recall for
  OK recall; models with a higher F1 weighted (e.g. Exp_06, 0.71) were not selected because their Recall OK is lower.
- The F1 macro of the eleven experiments stays between 0.51 and 0.58 even though the approaches are very different.
  One hypothesis consistent with this is that the available variables carry limited information about the target;
  the repository does not contain the analysis that would confirm it, and nothing here blames the data provider.
- The hold-out set has 1 999 parts and no confidence intervals were computed.

> **Version caveat.** The historical Exp_05 numbers are consistent with the *v2* pipeline in
> `scripts/export_exp05_model.py` (native categoricals, balanced class weights, threshold chosen on out-of-fold F1 macro).
> Re-running that script in a new environment gave Recall OK 0.36, F1 OK 0.35, F1 macro 0.57, ROC-AUC 0.62, i.e. close but
> not identical. The older script `research/models/experiment_05_ultimate_vae_fe.py` is a different (v1) pipeline and
> gives Recall OK 0.28. Details in [`docs/portfolio/verification.md`](docs/portfolio/verification.md).

## 6. Explainability and LLM integration

PLUTO keeps four things apart:

1. **Classifier prediction** — P(NOK) and the OK/NOK decision (NOK if P(NOK) is at least the model threshold).
2. **Feature contributions** — CatBoost SHAP values. They describe how the *model* reached its score: positive pushes
   towards NOK, negative towards OK. VAE reconstruction error and latent dimensions are computed features, not sensors.
3. **Natural-language interpretation** — an optional local LLM receives the prediction, the threshold actually used by
   the classifier and the selected SHAP table, and rephrases them. It can be wrong and has no access to the process.
4. **Physical causality of defects** — *cannot* be established with these tools. SHAP is not causal, and the
   assistant is a text generator, not an autonomous agent or a root-cause analysis system.

Ollama is opt-in (`--ollama-model <installed model>`), talks only to `127.0.0.1:11434`, refuses cloud-hosted models and
degrades to a plain message if the server or model is missing.

## 7. Getting started

Requirements: Python 3.11 (the only version tested; 3.10–3.12 are the declared target). PyTorch is the largest dependency.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-app.txt                    # CPU PyTorch: add --extra-index-url https://download.pytorch.org/whl/cpu
```

### Run the original industrial model

The repository includes the authorised Exp_05 v2 artifact and the anonymised project data. This starts the original
application without retraining. The app binds to `127.0.0.1` and does not create a public Gradio link.

```bash
python main.py --model models/exp05_vae_catboost_v2.pkl
```

At `http://127.0.0.1:7860/?__theme=dark`, try these input examples from the authorised anonymised datasets:

- [Single OK part from v2](data/prueba/pieza_ok.csv) and [single NOK part from v2](data/prueba/pieza_nok.csv).
- [Five-part v1 batch](data/prueba/lote_5_piezas.csv), which includes predictions from both classes.
- The pre-existing [`data_basic_10k.csv`](data/prueba/data_basic_10k.csv) is retained unchanged.

For a batch, select a row in the results and click **Ver Detalle de Pieza**. Its prediction and SHAP contributions are
shown in the individual panel, where you can ask the assistant about that selected part. The new CSV examples retain the
source values without scaling and omit the target and non-model columns. These are functional demonstrations, not an
independent evaluation set. See [`data/prueba/README.md`](data/prueba/README.md) for provenance and row selection.
You can also use other CSV or Excel files with columns recognised by the model; extra columns are ignored and missing
model inputs receive defaults.

To enable the local assistant, use two terminals. Ollama serves the model on loopback; PLUTO sends it the current
prediction and SHAP context. `qwen2.5:3b` is a tested example. Downloading it for the first time requires a network
connection; inference runs locally.

**Terminal 1 — Ollama server**

```bash
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve
```

**Terminal 2 — install the model if needed, then start PLUTO**

```bash
ollama list
ollama pull qwen2.5:3b                              # only if it is not installed yet
python main.py --model models/exp05_vae_catboost_v2.pkl --ollama-model qwen2.5:3b
```

### Synthetic alternative

The demo builds a very small model on fictional data in a few seconds, then lets you load OK or NOK examples and inspect
the prediction and SHAP table. To try its optional assistant:

```bash
ollama pull <model>                                    # any model you choose
python main.py --demo --ollama-model <model>
```

Other options:

```bash
python -m utils.demo ./demo-inputs                     # fictional CSV files for the upload / batch panels
pip install pytest && pytest                           # test suite (about one minute)
```

`--model` loads a joblib file, which can execute arbitrary code: only use artifacts you generated yourself or that
come from a source you trust. The synthetic demo trains its own model at startup. Training the historical
pipeline requires the authorised dataset (`python scripts/export_exp05_model.py --data <file> --output <pkl>`,
dependencies in `requirements-train.txt`). `requirements.txt` lists the larger set used by the research experiments.

## 8. Limitations and data privacy

- Academic prototype; results were not validated in production and the metrics above are modest.
- CTAG authorised public inclusion of the original anonymised dataset in [`data/raw/`](data/raw/), the derived results,
  trained models and technical documentation. The authors also approved portfolio publication.
  [Privacy, licences and permissions](docs/portfolio/privacy-and-permissions.md)
- The application binds to `127.0.0.1`, uses `share=False`, disables Gradio analytics and Hugging Face telemetry, and
  loads no remote fonts. A test checks that starting the app and making a prediction opens no non-local connection.
- Synthetic labels follow an invented rule: the demo shows how the pipeline works, not that it detects defects.
- SHAP and LLM text must not be used to decide physical corrective actions.

Possible future work (not done): confidence intervals and repeated splits, calibrated probabilities, a documented
data card, and the collection of additional process variables for evaluation.

## 9. Authors and acknowledgements

Developed by the CTG GT14 team.

- **Santiago Pereira Olmeda** · [GitHub](https://github.com/santipereeira)
- **Martín Rodríguez Penedo** · [GitHub](https://github.com/marrtinpenedo)
- **Lucas Andrea Martínez Calveiro** · [GitHub](https://github.com/lucasmtnz23)

Artificial Intelligence degree, University of Santiago de Compostela (USC), PIIA 2025/2026. Thanks to CTAG for
proposing the use case. A project-wide licence remains a team decision.
