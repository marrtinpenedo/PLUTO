# Verification report

Recorded on **2026-12-14** on Linux with Python 3.11.18 in a fresh virtual environment (`.venv`) built from
`requirements-app.txt` (with CPU PyTorch) plus `pytest`, `matplotlib` and `playwright`.

## 1. Automated test suite

Command run:

```bash
.venv/bin/python -m pytest tests -v -W ignore
```

Result: **14 passed in 11.53 s** (0 failed, 0 skipped).

| File | Tests | What was executed and verified |
|---|---:|---|
| `tests/test_demo_pipeline.py` | 7 | Reproducible fictional dataset generation; CSV example export (`synthetic-ok.csv`, `synthetic-nok.csv`, `synthetic-batch.csv`); `MLEngine.predict` / `predict_batch` consistency with the model threshold (`>= threshold` -> NOK); selection of one predicted OK and one predicted NOK example; CatBoost native SHAP ordering and additivity (`sum(ShapValues) == RawFormulaVal`); `MLEngine(path)` joblib round-trip using a synthetic test artifact; `FileNotFoundError` for missing model paths |
| `tests/test_llm_client.py` | 5 | `build_prompt` serialises the classifier's exact threshold, probability, label and SHAP table; `SYSTEM_PROMPT` explicitly disclaims physical causality and prohibits invention; graceful degradation when Ollama is unreachable (closed local port); `/api/tags` check and NDJSON streaming against a local mock HTTP server; refusal of `:cloud` models |
| `tests/test_local_launch.py` | 2 | `launch_local` enforces `server_name="127.0.0.1"` and `share=False`; launching `build_app(..., demo=True)` over loopback and calling `/predict_sample` via `gradio_client` returns an OK/NOK banner and SHAP table with `share_url is None` and **zero non-loopback DNS or socket connections** |

> **Telemetry catch during testing:** the first run of `test_local_launch.py` failed because `gradio_client`
> triggered `huggingface_hub` telemetry DNS lookups to `huggingface.co`. Adding `os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"`
> in `main.py` (alongside `GRADIO_ANALYTICS_ENABLED="False"`) eliminated those lookups and the test passed.

## 2. End-to-end checks outside pytest

- **Synthetic CSV generation:** `python -m utils.demo /tmp/demo-inputs` wrote `synthetic-ok.csv`, `synthetic-nok.csv`
  and `synthetic-batch.csv` with fictional columns (`signal_a`…`signal_d`, `group`).
- **Experiment comparison chart:** `python scripts/plot_experiment_comparison.py` generated
  `docs/assets/experiment_comparison.png` directly from `research/evaluation/experiment_results.json` without
  recomputing or altering any historical value.
- **Live Gradio demo & Playwright capture:** `python scripts/capture_demo_screenshots.py` launched `python main.py --demo`,
  drove the web UI in headless Chromium, executed both synthetic OK and NOK predictions, sent a query to the assistant
  with Ollama disabled, and produced:
  - `docs/assets/demo-ok.png`
  - `docs/assets/demo-nok.png`
  - `docs/assets/demo-assistant-unavailable.png`
  - `docs/assets/demo-walkthrough.webm`
  All three screenshots and the comparison chart were visually inspected.

## 3. Correspondence between historical Exp_05 results, scripts and exported model

All eleven experiment scripts in `research/models/` share the same stratified 80/20 split
(`test_size=0.20, stratify=y, random_state=42`, hold-out of `1 999` parts: `488 OK` / `1 511 NOK`, 75.6 % NOK).

Static pickle opcode inspection of the repository artifacts (without calling `joblib.load`) and local re-execution
of both Exp_05 scripts (output written to a temporary scratch folder outside the repository) established that **two
distinct pipelines** exist under the name Exp_05:

| Source | Pipeline | Threshold | Recall OK | F1 OK | Recall NOK | F1 NOK | F1 macro | F1 weighted | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `research/evaluation/experiment_results.json` (`Exp_05`, historical) | v2 (historical run) | — | **0.39** | **0.36** | **0.76** | **0.77** | **0.57** | **0.67** | — |
| `models/exp05_vae_catboost_v2.pkl` (static scan only) | v2 (95 num + 5 cat + `vae_err` + 12 `vae_l*` = 113 feats) | 0.4606 | — | — | — | — | — | — | — |
| `scripts/export_exp05_model.py` (local reproduction, CPU, 83.6 s) | v2 (native categoricals, `auto_class_weights="Balanced"`, OOF F1-macro threshold) | 0.4545 | 0.3607 | 0.3534 | 0.7803 | 0.7855 | 0.5694 | 0.6800 | 0.6228 |
| `models/exp05_vae_catboost.pkl` (static scan only) | v1 (123 feats incl. `kbd`, `oe`, `high_var`) | 0.6899 | — | — | — | — | — | — | — |
| `research/models/experiment_05_ultimate_vae_fe.py` (local run, CPU, 86.0 s) | v1 (`KBinsDiscretizer` + `OrdinalEncoder`, threshold subject to Recall NOK >= 0.85) | 0.6818 | 0.28 | 0.32 | 0.84 | 0.81 | 0.56 | 0.69 | — |

Conclusions:
- The historical `Exp_05` figures in `experiment_results.json` are consistent with the **v2** pipeline in
  `scripts/export_exp05_model.py` (and `models/exp05_vae_catboost_v2.pkl`), not with the older v1 script in
  `research/models/experiment_05_ultimate_vae_fe.py`.
- Minor numeric drift between the historical v2 run (Recall OK 0.39, threshold 0.4606) and the fresh reproduction
  (Recall OK 0.36, threshold 0.4545) is expected given different PyTorch/CatBoost versions, CPU execution and VAE
  sampling stochasticity. Historical metrics were **not** altered.
- A clarifying header note was added to `research/models/experiment_05_ultimate_vae_fe.py` so the two versions are
  not conflated.

## 4. What was NOT verified

- **Live Ollama inference:** `ollama` is not installed in this environment. Only the HTTP client, model discovery,
  cloud-model refusal, NDJSON streaming and error handling were verified (via a local mock HTTP server and a closed port).
- **Pre-existing `.pkl` files in `models/`:** intentionally not deserialised (`joblib.load` was never called on them)
  because their provenance was not independently verified.
- **Batch upload/download through the browser UI:** `MLEngine.predict_batch` and `utils.demo.write_examples` were
  verified in pytest, but file upload/download widgets were not driven in Playwright.
- **Other OS / Python versions:** verified only on Linux with Python 3.11.18 (not Windows, macOS, Python 3.10 or 3.12).

## 5. SHAP display follow-up

A targeted check on Python 3.11.18 exercised the Gradio callbacks for individual prediction and batch detail with
fictional inputs, controlled scaler parameters and a classifier test double. Both displayed the standardised numeric
input, the text category and a computed VAE feature under the new column heading. Each callback passes the feature
frame returned by its prediction to the explainer. The check required no model training or industrial artifact.

## 6. Dark theme and portfolio diagrams

The visual review started from the published `main` at `36f9cc1`. The original repository and the fork both
advertised that commit before work began.

- Mermaid 11.12.2 parsed and rendered both README flowcharts in Firefox. The 14 nodes and connections were
  visually checked with Mermaid's default and dark themes, using the fenced sources in each README.
- Gradio 5.50 uses its native dark theme when the URL contains `?__theme=dark`. The capture runs at 1920 × 1080
  with Playwright's dark colour scheme. The application theme supplies dark surfaces and text tokens for
  forms, tables and chat. The SHAP and batch tables enable cell wrapping. The capture blocks the iframe resize
  helper included in Gradio's HTML template and disables external name resolution in the browser.
  [Gradio theme settings](https://www.gradio.app/guides/theming-guide)
- The existing demo, LLM and local-launch tests ran on Python 3.11.18. Eleven passed. The two failures and one
  fixture error each needed a loopback socket, which this execution sandbox denies. The launch configuration
  test passed and the entry point still binds to `127.0.0.1` with `share=False`. A final targeted run of the
  prompt, cloud-model refusal and launch-default checks passed all four tests.
- A local capture run rendered the OK and NOK screens at 1920 × 1080 with the synthetic banner, dark controls and
  readable SHAP columns. The demo threshold is 0.50. The displayed P(NOK) values were 40.39% (OK) and 98.99% (NOK).
  The NOK table showed the largest positive contributions from `signal_a` (+2.737686), `signal_b` (+0.886691)
  and VAE latent dimension 0 (+0.506081).
- Ollama generated a real response with `qwen2.5:1.5b` during the earlier synthetic capture attempt. It incorrectly
  described SHAP as causal and speculated about the physical meaning of a latent feature, so that assistant capture
  and recording were not published. The industrial application screenshots now in the README were supplied by the team.
- Both READMEs link to the original recording and the synthetic walkthrough. The historical benchmark JSON,
  figure, dataset, application inference and model code retain their published content.
- The four original-application screenshots in `docs/assets/industrial-*` were copied without conversion from the
  project team's supplied images. SHA-256 checksums matched each source file; the images show the NOK prediction,
  batch results, selected-part detail, and assistant interaction. README instructions point to the versioned Exp_05
  v2 artifact and the existing input example / authorised workbook; no model training or inference was performed
  as part of this documentation update.
- The three new `data/prueba/` CSVs were derived from the authorised v1/v2 workbooks using unscaled source values and
  only model input columns. The versioned `exp05_vae_catboost_v2.pkl` predicted the specified v2 OK example as OK, the
  selected v2 example as NOK, and both classes in the five-row v1 batch. Its fifth-row application flow was exercised
  through the Gradio batch, row-selection and detail callbacks: five results were returned, one row was selected, and
  native CatBoost SHAP plus the prediction context for the chatbot were produced. This is a functional demonstration,
  not an independent evaluation.
- Ollama could not be contacted from this execution environment because local TCP sockets are blocked. The chatbot
  callback returned its normal unavailable message, and the constructed LLM context was checked against the selected
  row's prediction, current model threshold and SHAP contributions. No new LLM answer was generated for this batch.

### Local capture

Start Ollama on a free port 11434 with its cloud features disabled. The cached model used for the capture
procedure is `qwen2.5:1.5b`. [Ollama local configuration](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features)

```bash
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve
```

From another terminal, with the application's Python environment and Playwright installed:

```bash
ollama list
.venv/bin/python -m playwright install chromium
.venv/bin/python scripts/capture_demo_screenshots.py --ollama-model qwen2.5:1.5b
```

`PLUTO_BROWSER_EXECUTABLE` can point to an existing Chromium executable. The full capture preloads the local
model and waits for Gradio's completed chat event. It gives Ollama as long as it needs to respond. The assistant
image and recording are saved only after a response. The two prediction images are available independently via
`--predictions-only`.
