# PLUTO — Explainable AI for Industrial Quality Control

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

PLUTO combines an OK/NOK prediction, its CatBoost SHAP contributions and an optional natural-language explanation from local Ollama. The runnable demo generates fictional inputs and trains a small synthetic model at startup.

![PLUTO synthetic demo showing an NOK prediction and its SHAP table](docs/assets/demo-nok.png)

[OK prediction and SHAP table](docs/assets/demo-ok.png) · [Original application demo](doc/AVP3/Dise%C3%B1o%20sin%20t%C3%ADtulo.mp4) · [Reproducible synthetic demo](docs/assets/demo-walkthrough.webm)

The historical recording shows the original app, batch predictions and its assistant. The synthetic recording
shows the earlier prediction walkthrough. [Dark theme and local assistant capture](docs/portfolio/verification.md#local-capture)

## 4. System architecture

```mermaid
%%{init: {"flowchart": {"rankSpacing": 28, "nodeSpacing": 35}}}%%
flowchart TD
    Input["Process variables · CSV, Excel or form"] --> Validate["Gradio · validation and defaults"]
    Validate --> Numeric["Numeric · imputation and standardisation"]
    Validate --> Category["Categorical · missing-value fill and strings"]
    Numeric --> VAE["VAE · latent means and reconstruction error"]
    Numeric --> Features["CatBoost inputs · original and VAE features"]
    Category --> Features
    VAE --> Features
    Features --> Model["CatBoost · P(NOK)"]
    Model --> Decision["Decision · NOK if P(NOK) ≥ threshold, else OK"]
    Model --> SHAP["Native CatBoost SHAP · selected contributions"]
    Decision --> Result["Gradio · prediction and SHAP table"]
    SHAP --> Result
    Result --> Context["LLM context · prediction, threshold and contributions"]
    Question["Gradio · user question"] --> Context
    Context --> Ollama["Local Ollama · optional interpretation"]
    Ollama --> Answer["Gradio · natural-language response"]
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
python main.py --demo                                  # http://127.0.0.1:7860/?__theme=dark
```

The demo trains a very small model on fictional data in a few seconds, then lets you load an OK or a NOK example
and inspect the prediction and SHAP table. To try the assistant:

```bash
ollama pull <model>                                    # any model you choose
python main.py --demo --ollama-model <model>
```

Other options:

```bash
python -m utils.demo ./demo-inputs                     # fictional CSV files for the upload / batch panels
python main.py --model path/to/artifact.pkl            # authorised v2 artifact you trust (see below)
pip install pytest && pytest                           # test suite (about one minute)
```

`--model` loads a joblib file, which can execute arbitrary code: only use artifacts you generated yourself or that
come from a source you trust. The synthetic demo trains its own model at startup. Training the historical
pipeline requires the authorised dataset (`python scripts/export_exp05_model.py --data <file> --output <pkl>`,
dependencies in `requirements-train.txt`). `requirements.txt` lists the larger set used by the research experiments.

## 8. Limitations and data privacy

- Academic prototype; results were not validated in production and the metrics above are modest.
- CTAG authorised public inclusion of the original anonymised dataset in [`data/raw/`](data/raw/).
  The project review records the scope of that permission and the decisions still open for historical supporting
  materials. [Privacy, licences and permissions](docs/portfolio/privacy-and-permissions.md)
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
