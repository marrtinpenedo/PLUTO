"""Render the hand-composed PLUTO architecture SVGs from editable labels below."""

from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "architecture"
WIDTH, HEIGHT = 850, 930
NODE_WIDTH, NODE_HEIGHT = 230, 68

PALETTES = {
    "light": {
        "background": "#ffffff",
        "text": "#172033",
        "muted": "#526174",
        "edge": "#718096",
        "border": "#d8e0ea",
        "blue_fill": "#f1f6ff",
        "blue_line": "#3b6fd8",
        "teal_fill": "#effaf7",
        "teal_line": "#14816f",
        "violet_fill": "#f5f2ff",
        "violet_line": "#7555c9",
        "amber_fill": "#fff7eb",
        "amber_line": "#b76a1b",
    },
    "dark": {
        "background": "#0d1117",
        "text": "#f0f3f6",
        "muted": "#b1bac4",
        "edge": "#8b949e",
        "border": "#303943",
        "blue_fill": "#13243a",
        "blue_line": "#79a6ff",
        "teal_fill": "#102d2a",
        "teal_line": "#56d6bd",
        "violet_fill": "#241d3a",
        "violet_line": "#b39aff",
        "amber_fill": "#322414",
        "amber_line": "#ffbd70",
    },
}

# Each item is (id, center x, center y, color family, title lines, detail lines).
LABELS = {
    "en": [
        ("input", 425, 45, "blue", ["Process data"], ["CSV · Excel · form"]),
        ("validate", 425, 130, "blue", ["Gradio"], ["validate + default values"]),
        ("numeric", 270, 225, "teal", ["Numeric preprocessing"], ["impute + standardize"]),
        ("category", 580, 225, "teal", ["Categorical preprocessing"], ["fill missing + cast to text"]),
        ("vae", 270, 320, "teal", ["VAE"], ["latent means + reconstruction error"]),
        ("features", 580, 320, "teal", ["CatBoost feature set"], ["original + VAE features"]),
        ("model", 425, 410, "violet", ["CatBoost"], ["P(NOK)"]),
        ("decision", 270, 500, "violet", ["Threshold decision"], ["NOK if P(NOK) ≥ threshold"]),
        ("shap", 580, 500, "violet", ["Native CatBoost SHAP"], ["feature contributions"]),
        ("result", 425, 590, "blue", ["Gradio"], ["prediction + SHAP table"]),
        ("question", 130, 680, "blue", ["Gradio"], ["user question"]),
        ("context", 425, 680, "amber", ["LLM context"], ["prediction · threshold · SHAP"]),
        ("ollama", 425, 770, "amber", ["Local Ollama"], ["optional interpretation"]),
        ("answer", 425, 860, "amber", ["Gradio"], ["natural-language response"]),
    ],
    "es": [
        ("input", 425, 45, "blue", ["Variables de proceso"], ["CSV · Excel · formulario"]),
        ("validate", 425, 130, "blue", ["Gradio"], ["validar · valores por defecto"]),
        ("numeric", 270, 225, "teal", ["Preprocesamiento numérico"], ["imputar · estandarizar"]),
        ("category", 580, 225, "teal", ["Preprocesamiento categórico"], ["imputar · convertir a texto"]),
        ("vae", 270, 320, "teal", ["VAE"], ["medias latentes", "error de reconstrucción"]),
        ("features", 580, 320, "teal", ["Entradas de CatBoost"], ["originales + variables VAE"]),
        ("model", 425, 410, "violet", ["CatBoost"], ["P(NOK)"]),
        ("decision", 270, 500, "violet", ["Decisión por umbral"], ["NOK si P(NOK) ≥ umbral"]),
        ("shap", 580, 500, "violet", ["SHAP nativo de CatBoost"], ["contribuciones de variables"]),
        ("result", 425, 590, "blue", ["Gradio"], ["predicción + tabla SHAP"]),
        ("question", 130, 680, "blue", ["Gradio"], ["pregunta del usuario"]),
        ("context", 425, 680, "amber", ["Contexto del LLM"], ["predicción · umbral · SHAP"]),
        ("ollama", 425, 770, "amber", ["Ollama local"], ["interpretación opcional"]),
        ("answer", 425, 860, "amber", ["Gradio"], ["respuesta en lenguaje natural"]),
    ],
}

EDGES = [
    "M 425 79 V 96",                            # Input -> Validate
    "M 425 164 V 177 L 270 191",               # Validate -> Numeric
    "M 425 164 V 177 L 580 191",               # Validate -> Category
    "M 270 259 V 286",                         # Numeric -> VAE
    "M 385 259 L 520 286",                     # Numeric -> Features
    "M 580 259 V 286",                         # Category -> Features
    "M 385 320 H 465",                         # VAE -> Features
    "M 580 354 L 425 376",                     # Features -> Model
    "M 425 444 V 455 L 270 466",               # Model -> Decision
    "M 425 444 V 455 L 580 466",               # Model -> SHAP
    "M 270 534 L 345 556",                     # Decision -> Result
    "M 580 534 L 505 556",                     # SHAP -> Result
    "M 425 624 V 646",                         # Result -> Context
    "M 245 680 H 310",                         # Question -> Context
    "M 425 714 V 736",                         # Context -> Ollama
    "M 425 804 V 826",                         # Ollama -> Answer
]


def text_line(x: int, y: int, label: str, *, title: bool, colors: dict[str, str]) -> str:
    size = 14.2 if title else 12.2
    weight = 650 if title else 450
    fill = colors["text"] if title else colors["muted"]
    return (
        f'<text x="{x}" y="{y}" text-anchor="middle" '
        f'font-size="{size}px" font-weight="{weight}" fill="{fill}">'
        f'{escape(label)}</text>'
    )


def make_svg(language: str, theme: str) -> str:
    colors = PALETTES[theme]
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="850" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" lang="{language}" '
        f'aria-labelledby="title description">',
        "  <title id=\"title\">PLUTO system architecture</title>" if language == "en" else
        "  <title id=\"title\">Arquitectura de PLUTO</title>",
        "  <desc id=\"description\">" + (
            "Process data is validated, preprocessed, scored by CatBoost and optionally interpreted with a local LLM."
            if language == "en" else
            "Los datos de proceso se validan, preprocesan y evalúan con CatBoost, con interpretación opcional mediante un LLM local."
        ) + "</desc>",
        f'  <rect width="{WIDTH}" height="{HEIGHT}" fill="{colors["background"]}"/>',
        "  <defs>",
        f'    <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">',
        f'      <path d="M 0 0 L 10 5 L 0 10 z" fill="{colors["edge"]}"/>',
        "    </marker>",
        "  </defs>",
        "  <g fill=\"none\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
        f'     stroke="{colors["edge"]}" stroke-width="1.7" marker-end="url(#arrow)">',
    ]
    pieces.extend(f'    <path d="{edge}"/>' for edge in EDGES)
    pieces.append("  </g>")

    for node_id, cx, cy, family, title_lines, detail_lines in LABELS[language]:
        x, y = cx - NODE_WIDTH // 2, cy - NODE_HEIGHT // 2
        pieces.extend([
            f'  <g id="{node_id}">',
            f'    <rect x="{x}" y="{y}" width="{NODE_WIDTH}" height="{NODE_HEIGHT}" rx="9" '
            f'fill="{colors[family + "_fill"]}" stroke="{colors[family + "_line"]}" stroke-width="1.35"/>',
            f'    <path d="M {x + 1} {y + 10} V {y + NODE_HEIGHT - 10}" '
            f'stroke="{colors[family + "_line"]}" stroke-width="3" stroke-linecap="round"/>',
        ])
        if len(title_lines) == 1 and len(detail_lines) <= 1:
            title_ys = [cy - 5]
            detail_start = cy + 17
        elif len(title_lines) == 1:
            title_ys = [cy - 13]
            detail_start = cy + 9
        elif len(detail_lines) <= 1:
            title_ys = [cy - 15, cy + 1]
            detail_start = cy + 23
        else:
            title_ys = [cy - 19, cy - 4]
            detail_start = cy + 10
        for line, line_y in zip(title_lines, title_ys):
            pieces.append("    " + text_line(cx, line_y, line, title=True, colors=colors))
        for index, line in enumerate(detail_lines):
            pieces.append("    " + text_line(cx, detail_start + index * 13, line, title=False, colors=colors))
        pieces.append("  </g>")

    pieces.append("</svg>")
    return "\n".join(pieces) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for language in ("en", "es"):
        for theme in ("light", "dark"):
            name = f"pluto-architecture-{language}-{theme}.svg"
            (OUT / name).write_text(make_svg(language, theme), encoding="utf-8")


if __name__ == "__main__":
    main()
