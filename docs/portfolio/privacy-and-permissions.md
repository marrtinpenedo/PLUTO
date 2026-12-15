# Privacy, licences and permissions report

Audit state: **2026-12-14**, repository `marrtinpenedo/PLUTO` at `f1463de`, inspected locally only.
Method: local scripts returning inventories, counts and booleans. No industrial records, document text or credentials were
sent to any model or remote service, and **no pickle/joblib artifact was loaded**: pickles were inspected statically
(opcode scan for field names, counts and scalar settings). Document-text keyword checks reported counts and page numbers only.

> **Bottom line:** the project must not be made public as a fork or a copy until the authors and CTAG/USC confirm
> redistribution rights for the data, the derived files, the trained artifacts and the project documents.
> Anonymisation does not by itself grant a right to redistribute.

## 1. Inventory of what the original repository contains

| Category | Tracked at HEAD | Concern | Status |
|---|---|---|---|
| Raw datasets | `data/raw/Dataset_01_Anonimizado.xlsx` and `data/raw/Dataset_v2_anonimizado.xlsx` (9 995 rows, ID + target + 101 generically named variables each) | Industrial process data; header names are generic (`Variable N`); file metadata contains creator / last-modified-by fields | **Rights unconfirmed** |
| Derived CSV | `data/scaled/*` (10), `data/selected_by_random_forest/*` (10), `data/prueba/*` (1); about 111 MB for `data/` | Scaled/selected versions of the same records | **Rights unconfirmed**; same status as the raw data |
| Trained artifacts | `models/exp05_vae_catboost.pkl` (v1), `models/exp05_vae_catboost_v2.pkl` (v2) | Static scan: contain scaler, training medians, per-column min/max/mean, category values, thresholds; v2 has 95 numeric + 5 categorical inputs. Aggregate statistics of industrial data | **Rights unconfirmed**; provenance not independently verified, therefore not loaded |
| Notebooks | 14 files, 11 with stored outputs: 5 with data tables, 3 with images, 2 with tracebacks, 9 with local path strings; 1 empty file | Outputs may display rows or statistics | **Not cleaned**; no e-mail addresses found |
| Project documents | `doc/AVP1` (3 versions), `doc/AVP2`, `doc/AVP3` PDFs | Each AVP1 version mentions "confidencial" and "licencia" once (pages 10–11; AVP3 page 8). Text **not read** to respect the confidentiality constraint | **Human review needed** |
| Media | `doc/AVP3/*.mp4`, `*.jpeg` (a messaging-app screenshot), `*.png` (USC logo) | Content not inspected; may show people, screens or third-party material; logo has its own usage rules | **Human review needed** |
| Credentials | none found at HEAD or in history | Regex scan of all commits for private keys, GitHub/AWS/Hugging Face/OpenAI-style tokens and `password=` / `token=` / `api_key=` assignments: **no match**. `.gradio/certificate.pem` in history is a public certificate (no private key) | OK |

## 2. Git history findings

History was **not rewritten** and nothing was deleted.

| Finding | Detail | Consequence |
|---|---|---|
| `PLUTO.zip` (≈51 MB) in history | 60 entries: 20 CSV, 2 XLSX, 4 PDF, scripts, 1 PKL | Contains data and documents even if removed from HEAD |
| Both raw workbooks in history | `Dataset_01_Anonimizado.xlsx` and `Dataset_v2_anonimizado.xlsx` are tracked at HEAD and present in history | Removing them from HEAD does not purge them from history |
| 8 distinct `.pkl` blobs | v1/v2 Exp_05, divide-and-conquer experts, LightGBM and XGBoost models | Same status as current artifacts |
| 36 notebook blobs, 7 PDF blobs | Older versions of notebooks and AVP1 | Some no longer at HEAD (2 PDFs) |
| Author e-mail addresses in commit metadata | Five identities, personal and `noreply` addresses | Personal data visible in any copy of the history |

**Implication:** a fork or a clone carries all of the above. Making the original repository public also publishes them.
Removing files from HEAD does not remove them from history, and history rewriting needs explicit authorisation from all authors.

## 3. Licences and permissions

- No `LICENSE` file exists, so by default all rights are reserved by the authors. **No licence has been added**: it needs
  agreement from the three authors and, for data and documents, from the rights holder.
- Whether CTAG, USC or the course allows redistribution of the dataset, the derived files and the PDFs is **unknown**.
  The README of the original project says the data are anonymised (GDPR), which is a different question from redistribution.
- Third-party material: the USC logo and any media in `doc/AVP3` need their own check.
- Dependencies are standard open-source packages; the application does not use the `shap` package (CatBoost native SHAP).

## 4. Changes made to reduce exposure (code only)

- Default server is `127.0.0.1`, `share=False` (the original used `0.0.0.0` and `share=True`).
- Gradio analytics, version check and Hugging Face Hub telemetry are disabled; the Google Fonts import was removed.
- The Ollama client only uses `127.0.0.1:11434`, ignores proxy environment variables and refuses cloud-hosted models.
- The model loader no longer runs by default and `--model` is explicit, documented as a trusted-artifact-only option;
  `torch.load` is called with `weights_only=True`. (The joblib load itself can still execute code from an untrusted file.)
- Validation errors no longer echo raw user values back into the page.
- The demo uses invented variables (`signal_a`…`signal_d`, `group`) and a rule written for the demo.

## 5. Pending decisions (need a human)

1. Ask CTAG / the supervising professors in writing whether the dataset, derived CSVs, models and PDFs may be public.
2. Review the AVP1 "confidencial/licencia" passages (pp. 10–11) and the AVP3 media by hand.
3. Agree a licence among the three authors, if any, and confirm how the three full author names should be credited.
4. Decide whether the authors accept their e-mail addresses remaining in public history.
5. If any of the above is denied, use option B or C below.

## 6. Options for publication

| Option | What is published | Pros | Cons / requirements |
|---|---|---|---|
| **A. Authorised fork or public original** | Full repository including history | Keeps the source of truth; contributors' commits stay visible | Only if **every** item in section 1 and 2 is cleared in writing, or history is rewritten with the authors' consent |
| **B. Independent repository, authorised code + synthetic data** | This worktree's code, docs, synthetic demo, chart and screenshots; **without** `data/`, `models/*.pkl`, `doc/`, historical notebooks and history | Safe, runs out of the box, shows the engineering | Loses commit history; must credit all authors and link to the original; the metrics come from `experiment_results.json`, which is aggregate information that still needs the authors' consent to publish |
| **C. Technical showcase without code or data** | README, architecture diagram, screenshots of the synthetic demo, results chart | Zero redistribution risk | Reviewers cannot run it |

**Recommendation:** B for the portfolio (a clean repository created from this branch's tree), keeping the original as the
source of truth only if and when A is cleared. Until the written answer arrives, keep both repositories private, or publish C.
