"""Reproducible fictional inputs and an ephemeral VAE + CatBoost demo model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC_FIELDS = ["signal_a", "signal_b", "signal_c", "signal_d"]
CATEGORY_FIELD = "group"
LATENT_DIM = 2
DEMO_SEED = 41


def generate_data(rows: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Labels come from an invented rule applied to independent random draws."""
    rng = np.random.default_rng(seed)
    signals = rng.normal(size=(rows, len(NUMERIC_FIELDS))).round(4)
    groups = rng.choice(["group_a", "group_b"], size=rows)
    score = 1.8 * signals[:, 0] - 1.2 * signals[:, 1]
    score += 0.6 * signals[:, 2] ** 2 + 0.5 * (groups == "group_b")
    score += rng.normal(0, 0.2, size=rows)
    labels = (score > 0.7).astype(int)

    frame = pd.DataFrame(signals, columns=NUMERIC_FIELDS)
    frame[CATEGORY_FIELD] = groups
    return frame, labels


def write_examples(destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    frame, labels = generate_data(12, seed=DEMO_SEED + 1)
    frame[labels == 0].head(1).to_csv(destination / "synthetic-ok.csv", index=False)
    frame[labels == 1].head(1).to_csv(destination / "synthetic-nok.csv", index=False)
    frame.to_csv(destination / "synthetic-batch.csv", index=False)


def build_demo_engine():
    import torch
    from catboost import CatBoostClassifier
    from sklearn.preprocessing import StandardScaler

    from scripts.export_exp05_model import train_vae
    from utils.ml_engine import MLEngine

    inputs, labels = generate_data(512, seed=DEMO_SEED)
    numeric = inputs[NUMERIC_FIELDS]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(numeric)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(DEMO_SEED)
        vae = train_vae(scaled, latent_dim=LATENT_DIM, epochs=8, device=torch.device("cpu"))

    model = CatBoostClassifier(
        iterations=60, depth=4, learning_rate=0.15, random_seed=DEMO_SEED,
        thread_count=1, verbose=False, allow_writing_files=False,
    )
    artifacts = {
        "model": model,
        "scaler": scaler,
        "train_medians": numeric.median(),
        "num_cols": NUMERIC_FIELDS,
        "cat_cols": [CATEGORY_FIELD],
        "all_feats": [*inputs.columns, "vae_err", *[f"vae_l{i}" for i in range(LATENT_DIM)]],
        "latent_dim": LATENT_DIM,
        "threshold": 0.5,
        "col_stats": numeric.agg(["min", "max", "mean"]).to_dict(),
        "categories": {CATEGORY_FIELD: sorted(inputs[CATEGORY_FIELD].unique())},
    }
    engine = MLEngine.from_demo(artifacts, vae)
    model.fit(engine._transform(inputs), labels, cat_features=[CATEGORY_FIELD])
    return engine


def pick_examples(engine) -> dict[str, dict]:
    """One fictional row per predicted class, chosen with the demo engine itself."""
    frame, _ = generate_data(200, seed=DEMO_SEED + 2)
    labels, _, _ = engine.predict_batch(frame)
    examples = {}
    for label, title in (("OK", "Ejemplo sintético: predicho OK"), ("NOK", "Ejemplo sintético: predicho NOK")):
        matches = frame[labels == label]
        if len(matches):
            examples[title] = matches.iloc[0].to_dict()
    return examples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate fictional PLUTO input CSVs.")
    parser.add_argument("destination", type=Path)
    write_examples(parser.parse_args().destination)
