"""
app/ui.py
=========
Interfaz Gradio de PLUTO - Sistema de Inspección de Calidad Industrial (CTAG).

Responsabilidades:
    - Formulario manual agrupado en acordeones (variables numéricas y categóricas).
    - Botón de carga CSV para autocompletado automático de todos los campos.
    - Validación de rangos: warnings visuales (no bloqueantes) si un valor
      está fuera del rango detectado en el dataset de referencia.
    - Panel de resultados: banner OK/NOK + tabla SHAP.
    - Chatbot con streaming del LLM Ollama, con contexto SHAP inyectado.

Motor: Experimento 05 (VAE + CatBoost) - cargado desde `utils/ml_engine.py`.
"""

import tempfile
from html import escape
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from utils.ml_engine import MLEngine
from utils.explainer import SHAPExplainer
from utils.llm_client import (
    OllamaStatus,
    build_prompt,
    check_ollama,
    stream_response,
)

# ── Configuración de la UI ────────────────────────────────────────────────────
GROUP_SIZE = 4    # Inputs por fila dentro de un acordeón
SECTION_SZ = 20   # Variables por sección (acordeón)

# ══════════════════════════════════════════════════════════════════════════════
# ESTILOS CSS - Dark premium theme
# ══════════════════════════════════════════════════════════════════════════════

CSS = """
* { box-sizing: border-box; }
#demo-notice {
    position: sticky; top: 0; z-index: 20; padding: 10px 16px;
    background: #19365a; color: #e0f2fe; border: 1px solid #60a5fa; border-radius: 8px;
}

/* --- Banners ---------------------------------------------------------------- */
.ok-banner {
    background: linear-gradient(135deg, #022c22 0%, #064e3b 60%, #065f46 100%);
    border: 2px solid #34d399; border-radius: 16px;
    padding: 32px 24px; text-align: center; animation: fadeIn 0.35s ease;
}
.ok-banner h1 {
    color: #34d399; font-size: 2.8em; font-weight: 900; margin: 0;
    letter-spacing: -1px; text-shadow: 0 0 24px rgba(52,211,153,0.5);
}
.nok-banner {
    background: linear-gradient(135deg, #450a0a 0%, #7f1d1d 60%, #991b1b 100%);
    border: 2px solid #f87171; border-radius: 16px;
    padding: 32px 24px; text-align: center; animation: slamIn 0.25s ease;
}
.nok-banner h1 {
    color: #f87171; font-size: 2.8em; font-weight: 900; margin: 0;
    letter-spacing: -1px; text-shadow: 0 0 24px rgba(248,113,113,0.5);
}
.pending-banner {
    background: #1e293b; border: 2px dashed #3f4f63;
    border-radius: 16px; padding: 32px 24px; text-align: center;
}
.pending-banner h1 { color: #cbd5e1; font-size: 2em; margin: 0; }
.banner-sub { color: #e2e8f0; margin: 10px 0 0; font-size: 1.05em; }
.warning-banner {
    background: #1c1a07; border: 1px solid #ca8a04;
    border-radius: 10px; padding: 12px 18px; margin-top: 8px;
    color: #fbbf24; font-size: 0.9em;
}

@keyframes fadeIn { from { opacity:0; transform:scale(0.96); } to { opacity:1; transform:scale(1); } }
@keyframes slamIn { from { opacity:0; transform:scale(1.04); } to { opacity:1; transform:scale(1); } }

/* --- Header ----------------------------------------------------------------- */
#pluto-header {
    background: linear-gradient(135deg, #1a2844 0%, #0f172a 100%);
    border: 1px solid #2d4168; border-radius: 16px;
    padding: 22px 32px; margin-bottom: 22px;
}

/* --- Stat pill -------------------------------------------------------------- */
.stat-pill {
    background: #162032; border: 1px solid #2d4168;
    border-radius: 10px; padding: 10px 18px;
    text-align: center; min-width: 130px;
}

/* --- Separador -------------------------------------------------------------- */
.section-divider { border: 0; border-top: 1px solid #1e2d42; margin: 28px 0; }

/* Keep component colours on Gradio's native light and dark tokens. */
.gradio-container { max-width: 1680px !important; }
#pluto-header .header-meta { color: #b7c8e3; }
#shap-table th, #batch-table th { white-space: normal; }
#shap-table td, #batch-table td { overflow-wrap: anywhere; }
#chatbot .message { overflow-wrap: anywhere; }
"""

PENDING_HTML = """
<div class="pending-banner">
    <h1>Pendiente</h1>
    <p class="banner-sub">Introduce los valores y pulsa <strong>Comprobar</strong></p>
</div>"""


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _default_values(eng) -> list:
    """Valores por defecto para todos los inputs (media numérica / primera categoría)."""
    defaults = []
    for feat in eng.num_cols:
        st = eng.col_stats.get(feat, {})
        defaults.append(round(st.get("mean", 0.0), 4))
    for feat in eng.cat_cols:
        cats = eng.categories.get(feat, [])
        defaults.append(cats[0] if cats else None)
    return defaults


def _is_missing_value(value) -> bool:
    """True si el valor representa ausencia de dato en un input de Gradio."""
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _validation_html(errors: list[str], warnings_list: list[str]) -> str:
    """Construye el bloque HTML de errores y avisos de validacion."""
    blocks = []
    if errors:
        blocks.append(
            '<div class="warning-banner" style="border-color:#ef4444;color:#fecaca;">'
            '<b>Corrige estos valores antes de predecir:</b><br>'
            + "<br>".join(errors)
            + "</div>"
        )
    if warnings_list:
        blocks.append(
            '<div class="warning-banner">'
            '<b>Avisos de validacion:</b><br>'
            + "<br>".join(warnings_list)
            + "</div>"
        )
    return "".join(blocks)


def _build_manual_row(values: list, eng) -> tuple[dict, str, bool]:
    """
    Valida los inputs manuales y construye la fila interna para el modelo.

    - Numericos ausentes: se imputan con la media de entrenamiento y se avisa.
    - Numericos invalidos/no finitos: bloquean la prediccion.
    - Numericos fuera de rango: avisan, pero no bloquean.
    - Categoricos ausentes: se imputan con la primera categoria conocida.
    - Categoricos desconocidos: bloquean la prediccion.
    """
    row = {}
    errors: list[str] = []
    warnings_list: list[str] = []

    num_vals = values[: len(eng.num_cols)]
    cat_vals = values[len(eng.num_cols):]

    for feat, val in zip(eng.num_cols, num_vals):
        feat_html = escape(str(feat))
        st = eng.col_stats.get(feat, {})
        default = float(st.get("mean", 0.0))

        if _is_missing_value(val):
            row[feat] = default
            warnings_list.append(
                f"<b>{feat_html}</b>: valor ausente; se usa la media "
                f"<b>{default:.4f}</b>."
            )
            continue

        try:
            v = float(val)
        except (TypeError, ValueError):
            errors.append(
                f"<b>{feat_html}</b>: valor numérico inválido."
            )
            continue

        if not np.isfinite(v):
            errors.append(
                f"<b>{feat_html}</b>: el valor debe ser finito."
            )
            continue

        row[feat] = v
        if st and (v < st["min"] or v > st["max"]):
            warnings_list.append(
                f"<b>{feat_html}</b>: valor <b>{v:.4f}</b> fuera del rango "
                f"[{st['min']:.4f}, {st['max']:.4f}]."
            )

    for feat, val in zip(eng.cat_cols, cat_vals):
        feat_html = escape(str(feat))
        cats = eng.categories.get(feat, [])

        if _is_missing_value(val):
            default = cats[0] if cats else ""
            row[feat] = default
            warnings_list.append(
                f"<b>{feat_html}</b>: categoria ausente; se usa "
                f"<b>{escape(str(default))}</b>."
            )
            continue

        text_val = str(val)
        if cats and text_val not in cats:
            errors.append(
                f"<b>{feat_html}</b>: categoría no reconocida."
            )
            continue

        row[feat] = text_val

    return row, _validation_html(errors, warnings_list), bool(errors)


# ══════════════════════════════════════════════════════════════════════════════
# Construcción de la app Gradio
# ══════════════════════════════════════════════════════════════════════════════

def build_app(
    eng: MLEngine,
    *,
    demo: bool = False,
    ollama_model: str | None = None,
    examples: dict[str, dict] | None = None,
) -> gr.Blocks:
    """Construye y devuelve la aplicación Gradio completa.

    `examples` (solo demo): filas sintéticas por nombre de botón, para rellenar el formulario.
    """

    explainer = SHAPExplainer(eng)
    downloads = tempfile.TemporaryDirectory(prefix="pluto-batch-")

    ollama_ok = False
    ollama_msg = "Activa Ollama con la opción --ollama-model para usar el asistente."
    if ollama_model:
        status, ollama_msg = check_ollama(ollama_model)
        ollama_ok = status == OllamaStatus.SERVER_UP
    ollama_badge = "Disponible" if ollama_ok else "Inactivo"

    # Pre-computar secciones de acordeon (chunks de SECTION_SZ variables)
    orig_feats = eng.orig_feats      # num_cols + cat_cols
    sections: list[list[str]] = [
        orig_feats[i: i + SECTION_SZ]
        for i in range(0, len(orig_feats), SECTION_SZ)
    ]

    header_subtitle = (
        "Demostración con datos y modelo sintéticos · no usa datos de CTAG"
        if demo else "Prototipo académico USC · Caso de uso CTAG"
    )

    # ── Tema ──────────────────────────────────────────────────────────────────
    theme = gr.themes.Base(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
        font=["system-ui", "sans-serif"],
        font_mono=["monospace"],
    ).set(
        body_background_fill_dark="#0c1629",
        body_text_color_dark="#e2e8f0",
        body_text_color_subdued_dark="#b7c8e3",
        background_fill_primary_dark="#111c30",
        background_fill_secondary_dark="#16243a",
        block_background_fill_dark="#111c30",
        block_border_color_dark="#30425f",
        block_info_text_color_dark="#b7c8e3",
        block_label_text_color_dark="#b7c8e3",
        block_title_text_color_dark="#e2e8f0",
        border_color_primary_dark="#30425f",
        panel_background_fill_dark="#16243a",
        panel_border_color_dark="#30425f",
        input_background_fill_dark="#0d182a",
        input_border_color_dark="#30425f",
        input_border_color_focus_dark="#7dd3fc",
        input_placeholder_color_dark="#b7c8e3",
        table_even_background_fill_dark="#111c30",
        table_odd_background_fill_dark="#16243a",
        table_border_color_dark="#30425f",
        table_text_color_dark="#e2e8f0",
        color_accent_soft_dark="#19365a",
        link_text_color_dark="#7dd3fc",
        code_background_fill_dark="#0d182a",
        button_primary_background_fill_dark="#2459c8",
        button_primary_background_fill_hover_dark="#1e48a5",
        button_primary_border_color_dark="#5e8ff2",
        button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill_dark="#203451",
        button_secondary_background_fill_hover_dark="#2a4468",
        button_secondary_border_color_dark="#47658e",
        button_secondary_text_color_dark="#e2e8f0",
    )

    # ══════════════════════════════════════════════════════════════════════════
    # Blocks
    # ══════════════════════════════════════════════════════════════════════════
    with gr.Blocks(
        theme=theme, css=CSS, title="PLUTO · Prototipo académico",
        analytics_enabled=False, delete_cache=(3600, 3600),
    ) as app:
        if demo:
            gr.Markdown("**MODO DEMO · Datos y modelo sintéticos**", elem_id="demo-notice")

        state_result     = gr.State(value={})
        file_valid_state = gr.State(value=demo)    # True con fichero valido cargado (la demo no lo exige)
        batch_raw_state    = gr.State(value=None)  # X_aligned from batch prediction
        batch_selected_idx = gr.State(value=None)  # Selected row index in batch table

# ── CABECERA ──────────────────────────────────────────────────────────
        gr.HTML(f"""
        <div id="pluto-header">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:16px;">
            <div>
              <div style="font-size:2.2em;font-weight:900;color:#7dd3fc;letter-spacing:-1px;">
                PLUTO
              </div>
              <div class="header-meta" style="font-size:0.875em;margin-top:3px;">
                {header_subtitle}
              </div>
            </div>
            <div style="display:flex;gap:16px;flex-wrap:wrap;align-items:center;">
              
              <!-- CAJA 1 MODIFICADA -->
              <div class="stat-pill">
                <div class="header-meta" style="font-size:0.7em;text-transform:uppercase;letter-spacing:1px;">Modelo</div>
                <div style="color:#e2e8f0;font-weight:700;font-size:1.1em;">VAE + CatBoost</div>
              </div>
              
              <div class="stat-pill">
                <div class="header-meta" style="font-size:0.7em;text-transform:uppercase;letter-spacing:1px;">Variables</div>
                <div style="color:#e2e8f0;font-weight:700;font-size:1.1em;">{len(eng.num_cols) + len(eng.cat_cols)}</div>
                <div class="header-meta" style="font-size:0.75em;">{len(eng.num_cols)} num - {len(eng.cat_cols)} cat</div>
              </div>
              
              <div class="stat-pill">
                <div class="header-meta" style="font-size:0.7em;text-transform:uppercase;letter-spacing:1px;">LLM Ollama</div>
                <div style="font-weight:700;color:#e2e8f0;">{ollama_badge}</div>
                <div class="header-meta" style="font-size:0.75em;">{escape(ollama_model or "Sin configurar")}</div>
              </div>
              
            </div>
          </div>
        </div>
        """)

        # ════════════════════════════════════════════════════════════════════
        # FILA PRINCIPAL: FORMULARIO | RESULTADOS
        # ════════════════════════════════════════════════════════════════════
        with gr.Row(equal_height=False):

            # ── Columna izquierda: Formulario ─────────────────────────────
            with gr.Column(scale=5, min_width=400):
                gr.Markdown("### Variables de Proceso")
                gr.Markdown(
                    f"Introduce las **{len(orig_feats)} variables** de proceso. "
                    "Los campos muestran las medias del conjunto de entrenamiento. "
                    "O bien carga un **CSV o Excel** para autocompletado automatico."
                )

                # Carga de fichero (CSV o Excel)
                with gr.Row():
                    csv_upload = gr.File(
                        label="Cargar fichero (CSV o Excel)",
                        file_types=[".csv", ".xlsx", ".xls"],
                        scale=1,
                        height=125,
                        elem_id="csv_upload",
                    )

                range_warnings = gr.HTML(value="", label="")

                example_buttons: list[tuple[gr.Button, dict]] = []
                if demo and examples:
                    with gr.Row():
                        for name, example_row in examples.items():
                            example_buttons.append(
                                (gr.Button(name, variant="secondary", elem_id=f"example_{len(example_buttons)}"),
                                 example_row)
                            )

                with gr.Accordion("Ajuste Manual de Variables", open=demo):

                    input_comps: list = []

                    for sec_feats in sections:
                        sec_label = f"{sec_feats[0]}  ->  {sec_feats[-1]}"
                        with gr.Accordion(label=sec_label, open=demo):
                            for row_start in range(0, len(sec_feats), GROUP_SIZE):
                                row_feats = sec_feats[row_start: row_start + GROUP_SIZE]
                                with gr.Row():
                                    for feat in row_feats:
                                        if feat in eng.cat_cols:
                                            cats = eng.categories.get(feat, [])
                                            comp = gr.Dropdown(
                                                choices=cats,
                                                value=cats[0] if cats else None,
                                                label=feat,
                                                scale=1,
                                                min_width=120,
                                                elem_id=f"inp_{feat.replace(' ', '_')}",
                                            )
                                        else:
                                            st  = eng.col_stats.get(feat, {})
                                            rng = (
                                                f"Rango: [{st['min']:.2f}, {st['max']:.2f}]"
                                                if st else ""
                                            )
                                            comp = gr.Number(
                                                value=round(st.get("mean", 0.0), 4),
                                                label=feat if not rng else f"{feat}  ({rng})",
                                                scale=1,
                                                min_width=120,
                                                elem_id=f"inp_{feat.replace(' ', '_')}",
                                            )
                                        input_comps.append(comp)

                with gr.Row():
                    btn_predict = gr.Button(
                        "Comprobar Calidad",
                        variant="primary", size="lg", scale=3,
                        elem_id="btn_predict",
                    )
                    btn_clear = gr.Button(
                        "Limpiar",
                        variant="secondary", size="lg", scale=1,
                        elem_id="btn_clear",
                    )

            # ── Columna derecha: Resultados ───────────────────────────────
            with gr.Column(scale=5, min_width=400):
                gr.Markdown("### Resultado de Inspeccion")

                result_html = gr.HTML(value=PENDING_HTML)

                result_slider = gr.Slider(
                    minimum=0, maximum=1, value=0, step=0.001,
                    label=f"Probabilidad de NOK  (umbral = {eng.threshold:.4f})",
                    interactive=False,
                    visible=False,
                    elem_id="result_slider",
                )

                gr.Markdown(
                    "#### Top Variables por Impacto SHAP\n"
                    "La tabla muestra las entradas de CatBoost. Los valores numéricos del formulario "
                    "se estandarizan con `StandardScaler`, las categorías se muestran como texto y "
                    "las características del VAE se calculan a partir de las entradas numéricas.\n\n"
                    "_SHAP (+) empuja a NOK - SHAP (-) empuja a OK_"
                )
                shap_table = gr.DataFrame(value=None, label="", interactive=False, wrap=True, elem_id="shap-table")

        # ════════════════════════════════════════════════════════════════════
        # PREDICCION POR LOTES
        # ════════════════════════════════════════════════════════════════════
        gr.HTML('<hr class="section-divider">')
        gr.Markdown("### Prediccion por Lotes")
        gr.Markdown(
            f"Sube un fichero con **multiples filas** para obtener el veredicto de cada pieza. "
            f"Las columnas ausentes se imputan con la media. "
            f"Columnas numericas con texto invalido bloquean el lote."
        )

        with gr.Row():
            batch_file = gr.File(
                label="Fichero de lote (CSV o Excel, multifila)",
                file_types=[".csv", ".xlsx", ".xls"],
                scale=4,
                height=125,
                elem_id="batch_file",
            )
            btn_batch = gr.Button(
                "Predecir Lote",
                variant="primary",
                size="lg",
                scale=1,
                min_width=160,
                elem_id="btn_batch",
            )

        batch_status   = gr.HTML(value="", label="")
        batch_table    = gr.DataFrame(
            value=None, label="Resultados del lote", interactive=False, wrap=True, elem_id="batch-table",
        )
        batch_download = gr.File(label="Descargar resultados (CSV)", interactive=False, elem_id="batch_download")
        batch_selected_html = gr.HTML(value="")
        btn_batch_detail = gr.Button(
            "Ver Detalle de Pieza",
            variant="primary",
            size="lg",
            visible=False,
            elem_id="btn_batch_detail",
        )

        # ════════════════════════════════════════════════════════════════════
        # CHATBOT
        # ════════════════════════════════════════════════════════════════════
        gr.HTML('<hr class="section-divider">')
        with gr.Column(elem_id="assistant-panel"):
            gr.Markdown(
                "### Asistente de interpretación" + (" · demo sintética" if demo else ""),
                elem_id="assistant-heading",
            )
            gr.Markdown(
                "Pregunta al asistente sobre la inspeccion actual. "
                "Se envían la pregunta, la predicción, el umbral y la tabla SHAP seleccionada a Ollama en loopback.\n\n"
                + (
                    "> **Ollama disponible.** La salida generada interpreta la predicción y sus contribuciones."
                    if ollama_ok else
                    f"> {ollama_msg}"
                )
            )

            chatbot = gr.Chatbot(label="", height=420, elem_id="chatbot", type="messages")

            with gr.Row():
                user_input = gr.Textbox(
                    placeholder=(
                        "Ej: ¿Qué contribuciones elevaron la puntuación NOK? "
                        "¿Qué variable tiene más peso? "
                    ),
                    label="", lines=2, scale=9,
                    show_label=False, elem_id="chat_input",
                )
                btn_send = gr.Button(
                    "Enviar ->", variant="primary",
                    scale=1, min_width=100, elem_id="btn_send",
                )

        # ════════════════════════════════════════════════════════════════════
        # MANEJADORES DE EVENTOS
        # ════════════════════════════════════════════════════════════════════

        # ── Predicción ────────────────────────────────────────────────────
        def on_predict(file_valid, *args):
            # Guardia: sin fichero valido no hay prediccion
            if not file_valid:
                blocked_html = (
                    '<div class="warning-banner" style="border-color:#ef4444;color:#fecaca;">'
                    '<b>Prediccion no disponible.</b> '
                    'Carga un fichero CSV o Excel valido antes de comprobar la calidad.'
                    '</div>'
                )
                return "", blocked_html, 0.0, pd.DataFrame(), {}

            values = list(args)
            row, validation_html, has_errors = _build_manual_row(values, eng)

            if has_errors:
                err_html = """
                <div class="pending-banner">
                    <p style="color:#f87171;font-size:1.1em;">Prediccion bloqueada por datos invalidos</p>
                    <p style="color:#94a3b8;font-size:0.9em;">Corrige los campos indicados antes de comprobar la calidad.</p>
                </div>"""
                return validation_html, err_html, 0.0, pd.DataFrame(), {}

            try:
                label, proba, df_fe = eng.predict(row)
                top_k = explainer.explain(df_fe, top_k_range=(3, 10))

                if label == "OK":
                    html = f"""
                    <div class="ok-banner">
                        <h1>PIEZA OK</h1>
                        <p class="banner-sub">Predicción del modelo · P(NOK) = {proba:.2%}</p>
                    </div>"""
                else:
                    html = f"""
                    <div class="nok-banner">
                        <h1>PIEZA NOK</h1>
                        <p class="banner-sub">Predicción del modelo · P(NOK) = {proba:.2%}</p>
                    </div>"""

                shap_df = pd.DataFrame(
                    [
                        {
                            "Variable":          name,
                            "Valor de entrada a CatBoost": round(float(val), 4) if isinstance(val, (int, float, np.number)) else val,
                            "SHAP Neto":         round(sv, 6),
                            "Direccion":         "NOK" if sv > 0 else ("OK" if sv < 0 else "Neutral"),
                        }
                        for name, val, sv in top_k
                    ],
                    columns=["Variable", "Valor de entrada a CatBoost", "SHAP Neto", "Direccion"],
                )

                state = {"label": label, "proba": proba, "top_k": top_k}
                return validation_html, html, proba, shap_df, state

            except Exception:
                err_html = f"""
                <div class="pending-banner">
                    <p style="color:#f87171;font-size:1.1em;">Error durante la prediccion</p>
                </div>"""
                return validation_html, err_html, 0.0, pd.DataFrame(), {}

        btn_predict.click(
            fn=on_predict,
            api_name="predict_sample",
            inputs=[file_valid_state, *input_comps],
            outputs=[range_warnings, result_html, result_slider, shap_table, state_result],
            show_progress="full",
        )

        # ── Ejemplos sintéticos (solo demo) ───────────────────────────────
        for button, example_row in example_buttons:
            example_values = [example_row[feat] for feat in orig_feats]
            button.click(fn=lambda values=example_values: values, inputs=[], outputs=input_comps)

        # ── Limpiar ───────────────────────────────────────────────────────
        def on_clear():
            defs = _default_values(eng)
            # Fuera de la demo el operario debe volver a cargar un fichero tras limpiar
            return ("", PENDING_HTML, 0.0, pd.DataFrame(), {}, demo, *defs)

        btn_clear.click(
            fn=on_clear,
            inputs=[],
            outputs=[range_warnings, result_html, result_slider, shap_table, state_result,
                     file_valid_state, *input_comps],
        )

        # ── Autocompletado desde fichero (CSV o Excel) con validación estricta ──
        def on_csv_upload(file_obj):
            """
            Valida el fichero antes de autofill.
            Solo pone file_valid_state=True si el fichero se leyó correctamente
            Y todas las columnas numéricas presentes tienen valores parseables.
            Columnas ausentes del fichero se imputan silenciosamente (subset valido).
            """
            _no_warn   = ""     # sin aviso
            _defaults  = _default_values(eng)

            if file_obj is None:
                return _no_warn, False, *_defaults

            # 1. Leer el fichero (error de lectura = bloqueo)
            try:
                path = Path(file_obj.name)
                ext  = path.suffix.lower()
                if ext in (".xlsx", ".xls"):
                    df_csv = pd.read_excel(path, nrows=1)
                else:
                    df_csv = pd.read_csv(path, nrows=1)
            except Exception:
                err_html = (
                    '<div class="warning-banner" style="border-color:#ef4444;color:#fecaca;">'
                    '<b>Fichero no valido.</b> No se pudo leer el contenido.<br>'
                    '</div>'
                )
                return err_html, False, *_defaults

            # 2. Fichero vacío
            if df_csv.empty:
                err_html = (
                    '<div class="warning-banner" style="border-color:#ef4444;color:#fecaca;">'
                    '<b>Fichero vacio.</b> El archivo no contiene filas de datos.'
                    '</div>'
                )
                return err_html, False, *_defaults

            # 3. Normalización de cabeceras
            raw_cols       = {str(c).strip().casefold(): c for c in df_csv.columns}
            row_data       = df_csv.iloc[0]
            vals: list     = []
            invalid_cols: list = []   # numéricas presentes con valor no parseable
            matched_count  = 0

            for feat in eng.orig_feats:  # num_cols + cat_cols
                feat_clean = feat.strip().casefold()

                if feat_clean in raw_cols:
                    matched_count += 1
                    val = row_data[raw_cols[feat_clean]]

                    if feat in eng.num_cols:
                        try:
                            parsed = float(val)
                            if not np.isfinite(parsed):
                                raise ValueError("no finito")
                            vals.append(parsed)
                        except (ValueError, TypeError):
                            # Columna presente pero con valor inválido → registrar
                            invalid_cols.append(f"<b>{escape(feat)}</b>")
                            # Placeholder; si hay invalidos el fichero se bloquea
                            vals.append(round(eng.col_stats.get(feat, {}).get("mean", 0.0), 4))
                    else:
                        vals.append(None if _is_missing_value(val) else str(val))
                else:
                    # Columna ausente → imputa silenciosamente (subset valido)
                    if feat in eng.num_cols:
                        vals.append(round(eng.col_stats.get(feat, {}).get("mean", 0.0), 4))
                    else:
                        cats = eng.categories.get(feat, [])
                        vals.append(cats[0] if cats else None)

            # 4. Evaluación final del fichero
            if matched_count == 0:
                err_html = (
                    '<div class="warning-banner" style="border-color:#ef4444;color:#fecaca;">'
                    '<b>Fichero no reconocido.</b> Ninguna columna coincide con las '
                    'variables del modelo activo.'
                    '</div>'
                )
                return err_html, False, *_defaults

            if invalid_cols:
                cols_list = "<br>".join(invalid_cols)
                n_inv = len(invalid_cols)
                err_html = (
                    '<div class="warning-banner" style="border-color:#ef4444;color:#fecaca;">'
                    f'<b>Fichero invalido:</b> {n_inv} columna(s) numerica(s) '
                    f'contienen valores no numericos. Corrige el fichero y vuelve a subirlo.<br><br>'
                    f'{cols_list}'
                    '</div>'
                )
                return err_html, False, *_defaults

            # 5. Fichero limpio → autofill habilitado
            return _no_warn, True, *vals

        csv_upload.change(
            fn=on_csv_upload,
            api_name="upload_sample",
            inputs=[csv_upload],
            outputs=[range_warnings, file_valid_state, *input_comps],
        )

        # ── Prediccion por lotes ──────────────────────────────────────────
        def on_batch_predict(file_obj):
            """
            Valida y predice un fichero con N filas.
            NaN en columnas numericas: se imputa con la media (silencioso).
            Texto en columna numerica presente: bloquea el lote completo.
            """
            _empty = pd.DataFrame(columns=["Fila", "Veredicto", "P(NOK)", "P(OK)"])

            if file_obj is None:
                return (
                    '<div class="warning-banner" style="border-color:#ef4444;color:#fecaca;">'
                    '<b>Sin fichero.</b> Carga un CSV o Excel antes de predecir el lote.'
                    '</div>',
                    _empty, None, None,
                )

            # 1. Leer fichero completo
            try:
                path = Path(file_obj.name)
                ext  = path.suffix.lower()
                df_raw = pd.read_excel(path) if ext in (".xlsx", ".xls") else pd.read_csv(path)
            except Exception:
                return (
                    f'<div class="warning-banner" style="border-color:#ef4444;color:#fecaca;">'
                    f'<b>Fichero no valido.</b> No se pudo leer el contenido.<br>'
                    '</div>',
                    _empty, None, None,
                )

            if df_raw.empty:
                return (
                    '<div class="warning-banner" style="border-color:#ef4444;color:#fecaca;">'
                    '<b>Fichero vacio.</b> El archivo no contiene filas de datos.</div>',
                    _empty, None, None,
                )

            # 2. Normalizacion de cabeceras
            raw_cols  = {str(c).strip().casefold(): c for c in df_raw.columns}
            orig_cols = eng.num_cols + eng.cat_cols

            if not any(f.strip().casefold() in raw_cols for f in orig_cols):
                return (
                    '<div class="warning-banner" style="border-color:#ef4444;color:#fecaca;">'
                    '<b>Fichero no reconocido.</b> Ninguna columna coincide con las '
                    'variables del modelo activo.</div>',
                    _empty, None, None,
                )

            # 3. Validacion estricta: texto en numericas presentes (NaN se tolera)
            invalid_info: list[str] = []
            for feat in eng.num_cols:
                if len(invalid_info) >= 11:
                    break
                feat_clean = feat.strip().casefold()
                if feat_clean not in raw_cols:
                    continue
                for row_idx, val in df_raw[raw_cols[feat_clean]].items():
                    if pd.isna(val):
                        continue
                    try:
                        fv = float(val)
                        if not np.isfinite(fv):
                            raise ValueError()
                    except (ValueError, TypeError):
                        invalid_info.append(
                            f"Fila {int(row_idx)+1}, columna <b>{escape(feat)}</b>."
                        )
                        if len(invalid_info) >= 10:
                            invalid_info.append("... (primeros 10 errores)")
                            break

            if invalid_info:
                return (
                    f'<div class="warning-banner" style="border-color:#ef4444;color:#fecaca;">'
                    f'<b>Lote invalido:</b> columnas numericas con valores no numericos.<br><br>'
                    f'{"<br>".join(invalid_info)}</div>',
                    _empty, None, None,
                )

            # 4. Alinear DataFrame con las 102 variables del motor
            X_aligned = pd.DataFrame(index=range(len(df_raw)))
            for feat in orig_cols:
                feat_clean = feat.strip().casefold()
                if feat_clean in raw_cols:
                    X_aligned[feat] = df_raw[raw_cols[feat_clean]].values
                elif feat in eng.num_cols:
                    X_aligned[feat] = eng.col_stats.get(feat, {}).get("mean", 0.0)
                else:
                    cats = eng.categories.get(feat, [])
                    X_aligned[feat] = cats[0] if cats else ""

            # 5. Transformar y predecir el lote completo de una sola vez
            try:
                labels, probas, _ = eng.predict_batch(X_aligned)
            except Exception:
                return (
                    f'<div class="warning-banner" style="border-color:#ef4444;color:#fecaca;">'
                    '<b>Error durante la predicción del lote.</b></div>',
                    _empty, None, None,
                )

            # 6. Tabla de resultados
            n_total = len(labels)
            n_nok   = sum(1 for lbl in labels if lbl == "NOK")
            n_ok    = n_total - n_nok
            results_df = pd.DataFrame({
                "Fila":      list(range(1, n_total + 1)),
                "Veredicto": labels,
                "P(NOK)":    [round(float(p), 4) for p in probas],
                "P(OK)":     [round(float(1 - p), 4) for p in probas],
            })

            status_html = (
                '<div class="warning-banner" '
                'style="border-color:#34d399;color:#34d399;background:#022c22;">'
                f'<b>Lote procesado:</b> {n_total} piezas &nbsp;|&nbsp; '
                f'OK: {n_ok} ({n_ok/n_total:.1%}) &nbsp;|&nbsp; '
                f'NOK: {n_nok} ({n_nok/n_total:.1%})'
                '</div>'
            )

            # 7. CSV temporal para descarga
            tmp = tempfile.NamedTemporaryFile(
                mode="w", suffix="_pluto_lote.csv", dir=downloads.name, delete=False, encoding="utf-8"
            )
            with tmp:
                results_df.to_csv(tmp, index=False)

            return status_html, results_df, tmp.name, X_aligned

        btn_batch.click(
            fn=on_batch_predict,
            api_name="predict_batch",
            inputs=[batch_file],
            outputs=[batch_status, batch_table, batch_download, batch_raw_state],
            show_progress="full",
        ).then(
            fn=lambda: ("", gr.update(visible=False), None),
            outputs=[batch_selected_html, btn_batch_detail, batch_selected_idx],
        )

        # ── Seleccion de fila en lote ────────────────────────────────────
        def on_batch_select(evt: gr.SelectData, results_df_val):
            if results_df_val is None or (isinstance(results_df_val, pd.DataFrame) and results_df_val.empty):
                return None, "", gr.update(visible=False)
            row_idx = evt.index[0]
            if row_idx < 0 or row_idx >= len(results_df_val):
                return None, "", gr.update(visible=False)
            row_data = results_df_val.iloc[row_idx]
            verdict = row_data["Veredicto"]
            fila = int(row_data["Fila"])
            pnok = row_data["P(NOK)"]
            color = "#34d399" if verdict == "OK" else "#f87171"
            html = (
                f'<div class="warning-banner" style="border-color:{color};color:{color};">'
                f'<b>Pieza seleccionada:</b> Fila {fila} — Veredicto: {verdict} — '
                f'P(NOK): {pnok}</div>'
            )
            return row_idx, html, gr.update(visible=True)

        batch_table.select(
            fn=on_batch_select,
            inputs=[batch_table],
            outputs=[batch_selected_idx, batch_selected_html, btn_batch_detail],
        )

        # ── Detalle de pieza desde lote ──────────────────────────────────
        def on_batch_detail(selected_idx, batch_raw_df):
            _defs = _default_values(eng)

            if selected_idx is None or batch_raw_df is None:
                err = (
                    '<div class="warning-banner" style="border-color:#ef4444;color:#fecaca;">'
                    '<b>Sin seleccion.</b> Haz clic en una fila de la tabla de lote primero.'
                    '</div>'
                )
                return ("", err, 0.0, pd.DataFrame(), {}, [], True, *_defs)

            try:
                row = batch_raw_df.iloc[selected_idx].to_dict()
                label, proba, df_fe = eng.predict(row)
                top_k = explainer.explain(df_fe, top_k_range=(3, 10))

                if label == "OK":
                    html = (
                        '<div class="ok-banner">'
                        f'<h1>PIEZA OK</h1>'
                        f'<p class="banner-sub">Predicción del modelo · P(NOK) = {proba:.2%}</p>'
                        '</div>'
                    )
                else:
                    html = (
                        '<div class="nok-banner">'
                        f'<h1>PIEZA NOK</h1>'
                        f'<p class="banner-sub">Predicción del modelo · P(NOK) = {proba:.2%}</p>'
                        '</div>'
                    )

                shap_df = pd.DataFrame(
                    [
                        {
                            "Variable":  name,
                            "Valor de entrada a CatBoost": round(float(val), 4) if isinstance(val, (int, float, np.number)) else val,
                            "SHAP Neto": round(sv, 6),
                            "Direccion": "NOK" if sv > 0 else ("OK" if sv < 0 else "Neutral"),
                        }
                        for name, val, sv in top_k
                    ],
                    columns=["Variable", "Valor de entrada a CatBoost", "SHAP Neto", "Direccion"],
                )

                state = {"label": label, "proba": proba, "top_k": top_k}

                # Build form values in the same order as input_comps (num_cols then cat_cols)
                form_vals = []
                for feat in eng.num_cols:
                    v = row.get(feat)
                    if v is None or (isinstance(v, float) and not np.isfinite(v)):
                        v = round(eng.col_stats.get(feat, {}).get("mean", 0.0), 4)
                    else:
                        try:
                            v = round(float(v), 4)
                        except (ValueError, TypeError):
                            v = round(eng.col_stats.get(feat, {}).get("mean", 0.0), 4)
                    form_vals.append(v)
                for feat in eng.cat_cols:
                    v = row.get(feat)
                    if v is None or (isinstance(v, float) and pd.isna(v)):
                        cats = eng.categories.get(feat, [])
                        v = cats[0] if cats else ""
                    form_vals.append(str(v))

                return ("", html, proba, shap_df, state, [], True, *form_vals)

            except Exception:
                err_html = (
                    '<div class="pending-banner">'
                    f'<p style="color:#f87171;font-size:1.1em;">Error durante la prediccion</p>'
                    f''
                    '</div>'
                )
                return ("", err_html, 0.0, pd.DataFrame(), {}, [], True, *_defs)

        btn_batch_detail.click(
            fn=on_batch_detail,
            inputs=[batch_selected_idx, batch_raw_state],
            outputs=[range_warnings, result_html, result_slider, shap_table,
                     state_result, chatbot, file_valid_state, *input_comps],
            show_progress="full",
        )

        # ── Chat ──────────────────────────────────────────────────────────
        def on_chat(user_msg: str, history: list, result: dict):
            if not user_msg or not user_msg.strip():
                yield history, ""
                return

            if not result or not result.get("label"):
                reply = (
                    "No hay una predicción activa.\n\n"
                    "Introduce las variables y pulsa **Comprobar Calidad** primero."
                )
                yield history + [{"role": "user", "content": user_msg}, {"role": "assistant", "content": reply}], ""
                return

            if ollama_model:
                status, reply = check_ollama(ollama_model)
            else:
                status, reply = None, "Ollama está desactivado para esta sesión."
            if status != OllamaStatus.SERVER_UP:
                yield history + [{"role": "user", "content": user_msg}, {"role": "assistant", "content": reply}], ""
                return

            prompt  = build_prompt(
                result["label"],
                result["proba"],
                eng.threshold,
                result.get("top_k", []),
                user_msg,
                demo=demo,
            )
            
            # Añadimos el mensaje del usuario y un placeholder para el asistente
            history = history + [
                {"role": "user", "content": user_msg}, 
                {"role": "assistant", "content": ""}
            ]
            
            for partial in stream_response(prompt, model=ollama_model):
                history[-1]["content"] = partial
                yield history, ""

        btn_send.click(
            fn=on_chat,
            api_name="ask",
            inputs=[user_input, chatbot, state_result],
            outputs=[chatbot, user_input],
        )
        user_input.submit(
            fn=on_chat,
            inputs=[user_input, chatbot, state_result],
            outputs=[chatbot, user_input],
        )

    return app
