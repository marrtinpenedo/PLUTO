# Industrial input examples

Run the original Exp_05 v2 application from the repository root:

```bash
python main.py --model models/exp05_vae_catboost_v2.pkl
```

Use the CSV upload on `http://127.0.0.1:7860/?__theme=dark` for one of the individual examples or the five-row batch.
For the batch, select a row and click **Ver Detalle de Pieza** to calculate its SHAP contributions. The chatbot then
uses the prediction and explanation for that selected piece.

| File | Source and use |
|---|---|
| `pieza_ok.csv` | The 20th data record in `data/raw/Dataset_v2_anonimizado.xlsx`, predicted OK by the committed v2 model. The header occupies Excel row 1, so this is worksheet row 21. |
| `pieza_nok.csv` | A v2 data record predicted NOK by the committed v2 model. |
| `lote_5_piezas.csv` | Five records from `data/raw/Dataset_01_Anonimizado.xlsx` (v1), processed with the committed v2 model; the predictions include both OK and NOK. |
| `data_basic_10k.csv` | Pre-existing example retained unchanged. The new files above are the recommended input examples. |

The new files contain the source numeric and categorical input values without scaling. They omit the target (`Variable de
Salida`) and fields excluded from model inputs (`ID` and `Variable 02`). The v2 model applies its own stored imputation,
scaler and VAE transformations at runtime. The v1 batch is provided to demonstrate the application flow, not as an
independent evaluation set or a new estimate of model performance.
