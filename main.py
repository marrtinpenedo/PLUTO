"""Start the PLUTO academic prototype on the loopback interface."""

import argparse
import os

# Set these before Gradio is imported, including during app construction.
# Gradio telemetry/version check and the Hugging Face Hub client telemetry are disabled.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def launch_local(application):
    return application.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=False,
        quiet=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Use a model built from fictional data.")
    source.add_argument("--model", type=str, help="Path to a trusted, authorized v2 joblib artifact.")
    parser.add_argument("--ollama-model", help="Opt in to a model already installed in local Ollama.")
    args = parser.parse_args()

    from app.ui import build_app
    from utils.ml_engine import MLEngine

    examples = None
    if args.demo:
        from utils.demo import build_demo_engine, pick_examples
        engine = build_demo_engine()
        examples = pick_examples(engine)
    else:
        from pathlib import Path
        engine = MLEngine(Path(args.model))

    launch_local(build_app(
        engine, demo=args.demo, ollama_model=args.ollama_model, examples=examples,
    ))


if __name__ == "__main__":
    main()
