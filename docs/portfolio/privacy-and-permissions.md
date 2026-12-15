# Privacy, licences and permissions

The initial local audit covered `marrtinpenedo/PLUTO` at `f1463de` on 14 December 2026. This update records the
permission relayed by the project team on 15 December 2026 and reviews the remaining publication decisions.
The original repository is already public. The proposed integration keeps it as the source of truth for the
academic project, preserves its history and retains the authorised dataset and archived benchmarks.

## CTAG authorisation

CTAG's professional supervisor gave express permission to include the original industrial dataset publicly.
The supervisor confirmed to the team that the dataset is fully anonymised and contains no confidential data
or information. This permission covers the original dataset in the current `data/raw/`. Its two tracked XLSX
paths resolve to the same Git blob. The correspondence can be retained with the team's project records.

The permission is recorded for the specific dataset. The team should confirm its scope before treating distinct
historical workbook versions, derived CSVs, notebook outputs or archive copies as covered. Any broader grant or
dataset reuse licence would need to be documented separately. The application demo uses independently generated
fictional data and an in-memory model trained on those data.

## Authors' approval

Santiago Pereira Olmeda, Martín Rodríguez Penedo and Lucas Andrea Martínez Calveiro approved publishing PLUTO
in their portfolios. The team also confirmed that it holds written CTAG authorisation for the original anonymised
dataset. The underlying correspondence is held in the team's private records.

## Remaining publication decisions

| Material | Local evidence | Decision for the original repository and later fork |
| --- | --- | --- |
| Internal academic deliverables and diagrams | AVP1 describes access-controlled handling during development and identifies confidentiality risks. Its software-licensing entry is a budget item. AVP3 conditions some proposed future disclosures on CTAG policy. The PDFs also carry author names and project details. | Confirm with the course team and CTAG which reports, diagrams and revisions are intended for public distribution. Check historic copies alongside current files. |
| Historical audiovisual material | `doc/AVP3/` contains an application recording with audio, an image and the USC logo. The recording samples reviewed show the historical interface. | Review the full recording and image for on-screen details and identifiable people or voices. Confirm rights for the recording, embedded media and logo, and consent from identifiable participants where applicable. The new portfolio preview uses the synthetic recording and screenshots. |
| Trained industrial artifacts | Static inspection identified fitted scalers, training medians, column summaries and category values in the Exp_05 artifacts. History also contains other trained models. | Confirm redistribution rights for each model with the team and CTAG. Establish artifact provenance separately before any deserialisation. The audited versioned joblib/pickle artifacts were inspected as bytes and were never loaded. |
| Historical bundles | `PLUTO.zip` remains reachable in history and contains XLSX, CSVs, PDFs, source and a PKL. The earlier inventory also found notebook outputs with tables or local paths and historic PDF and model versions. | Review the ZIP as a bundle. Its components inherit their respective permission decisions. Request confirmation for retained derivative data in the same scope discussion. |
| Code and authorship | The three authors approved portfolio publication. There is no project `LICENSE` file. Academic covers record the three full names. GitHub associates all three contributors with commits, where author email addresses also appear. | Preserve attribution. Confirm any applicable institutional or third-party rights before redistribution. Treat a future repository licence as a separate team decision. |
| Experimental evidence | Aggregate benchmark results are tracked in `research/evaluation/experiment_results.json`. The new figure derives from that file. | Keep the benchmark archive intact in the PR and present the figure with the project's provenance. |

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

1. Review the local `docs/portfolio-showcase` diff against `main`. The proposed PR adds the loopback configuration,
   bilingual documentation, tests, aggregate figure and synthetic demo. It leaves the original `data/`, `models/`, `doc/`
   and benchmark JSON byte-for-byte unchanged.
2. The team approved publishing the branch and opening a PR to `marrtinpenedo/PLUTO:main`. The original maintainers
   should review the pending decisions above because the underlying assets are already publicly reachable.
3. Keep the PR open until the remaining permissions for the material to be redistributed are resolved. After merging,
   create the authorised fork
   under `santipereeira`. Inspect the history reachable from the branches selected for the fork. Removing a file in a later
   commit leaves earlier copies reachable. If a rights holder requests restricted access to any material, pause the fork
   and resolve the exposure in the original repository with the maintainers before copying its history.

The demo binds to loopback with public sharing disabled. Its privacy controls and test scope are recorded in
[the verification report](verification.md).
