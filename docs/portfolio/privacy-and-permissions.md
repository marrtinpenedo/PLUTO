# Privacy, licences and permissions

The initial local audit covered `marrtinpenedo/PLUTO` at `f1463de` on 14 December 2026. This report records the
publication confirmations relayed by the project team and the review of third-party material in the history.
The original repository is already public. The proposed integration keeps it as the source of truth for the
academic project, preserves its history and retains the authorised dataset and archived benchmarks.

## CTAG authorisation

CTAG's professional supervisor gave express permission to include the original industrial dataset publicly.
The supervisor confirmed to the team that the dataset is fully anonymised and contains no confidential data
or information. This permission covers the original dataset in the current `data/raw/`. Its two tracked XLSX
paths resolve to the same Git blob.

The team also relayed the supervisor's confirmation that CTAG has no objection to publishing the results derived
from the dataset, the trained models or the technical documentation. The confirmation concerns publication of
the PLUTO project in the authors' portfolios. Any general reuse licence would be a separate decision.
The demo uses independently generated fictional data and an in-memory model trained on those data.

## Authors' approval

Santiago Pereira Olmeda, Martín Rodríguez Penedo and Lucas Andrea Martínez Calveiro approved publishing PLUTO
in their portfolios. The team confirmed that it holds written CTAG authorisation for the original anonymised
dataset. It also confirmed that the USC logo may be retained in the public portfolio fork and that the historical
recording, including its audio and incorporated material, may be republished. The underlying correspondence is
held in the team's private records.

## Historical materials

| Material | Local evidence | Publication basis |
| --- | --- | --- |
| Academic deliverables and diagrams | AVP1 describes access-controlled handling during development. AVP3 discusses conditions on potential future disclosures. The reviewed plans and requirements identify the team authors. | CTAG's confirmation covers the project's technical documentation. The authors approved portfolio publication. |
| Historical audiovisual material and application screenshots | `doc/AVP3/` contains the USC logo, a benchmark chart and a recording of the historical interface with audio. `docs/assets/industrial-*` contains four screenshots supplied by the team showing the original application with anonymised project data. | The team confirmed coverage for the historical recording and screenshots for this publication. The chart and application results are project materials covered by CTAG's confirmation of derived results and technical documentation. [USC regulations, Article 15](https://www.lex.gal/normativa/detalle/10551) |
| Trained industrial artifacts | Static inspection identified fitted scalers, training medians, column summaries and category values in the Exp_05 artifacts. History also contains other trained models. | CTAG's confirmation covers the project's trained models. Runtime provenance remains a separate question. The versioned joblib and pickle artifacts were inspected as bytes. |
| Historical bundles | `PLUTO.zip` remains reachable in history and contains workbook copies, CSVs, PDFs, source and a PKL. The earlier inventory also found notebook outputs and historical document and model versions. | The applicable publication approvals follow the component material, including the original dataset, derived results, trained models and technical documentation. |
| Code and authorship | The three project authors approved portfolio publication. GitHub associates them with historical commits. There is no project `LICENSE` file. | Preserve the original attribution and history. A future project-wide licence remains a team decision. |
| Experimental evidence | Aggregate benchmarks are tracked in `research/evaluation/experiment_results.json`. The portfolio figure derives from that file. | CTAG's confirmation covers derived results. The archive retains its original content and provenance. |

The initial credential scan reported zero matches for the patterns tried. The historical Gradio PEM contains a public
certificate. These checks cover known patterns and the inspected history.

## Dependency and model licences

The tested runtime metadata identifies Apache-2.0 for Gradio, CatBoost and Requests, BSD terms for PyTorch, NumPy,
pandas, scikit-learn, xlrd and joblib, and MIT for openpyxl. CatBoost computes SHAP directly. The `shap` dependency in
the historical research environment is outside the runtime. These are dependency licences. Any future distribution that
bundles dependencies should check notices for the exact packages included. Ollama is optional and its MIT licence applies
to the server. Each downloaded LLM has its own terms. This branch carries the application's integration code and
its synthetic assets. [Ollama licence](https://github.com/ollama/ollama/blob/main/LICENSE)

## Integration and fork

The team approved integrating [PR #1](https://github.com/marrtinpenedo/PLUTO/pull/1) in the original repository
and creating the portfolio fork under `santipereeira`. The PR adds the loopback configuration, bilingual
documentation, tests, aggregate figure and synthetic demo. The original `data/`, `models/`, `doc/` and
benchmark JSON retain their content. The recorded confirmations cover the identified publication decisions for
the repository and its historical assets.

The demo binds to loopback with public sharing disabled. Its privacy controls and test scope are recorded in
[the verification report](verification.md).
