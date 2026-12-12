"""Chargement du jeu de données UCI « Post-Operative Patient » (id 82).

Le fichier brut contient 90 patients décrits par 8 attributs (7 catégoriels
ordinaux + 1 entier, COMFORT) et une classe de décision ADM-DECS :
    I : unité de soins intensifs, S : retour à domicile, A : service général.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile

import pandas as pd

from src.common.utils import DATA_DIR

# --------------------------------------------------------------------------- #
# Description du jeu de données
# --------------------------------------------------------------------------- #
DATASET_URL = "https://archive.ics.uci.edu/static/public/82/post+operative+patient.zip"
RAW_FILE = DATA_DIR / "post-operative.data"
NAMES_FILE = DATA_DIR / "post-operative.names"

TARGET = "ADM-DECS"
NUMERIC_FEATURES = ["COMFORT"]

# Attributs catégoriels avec l'ordre naturel de leurs modalités
# (du « plus favorable / plus bas » au « plus défavorable / plus haut »).
CATEGORICAL_FEATURES: dict[str, list[str]] = {
    "L-CORE": ["low", "mid", "high"],
    "L-SURF": ["low", "mid", "high"],
    "L-O2": ["poor", "fair", "good", "excellent"],
    "L-BP": ["low", "mid", "high"],
    "SURF-STBL": ["unstable", "mod-stable", "stable"],
    "CORE-STBL": ["unstable", "mod-stable", "stable"],
    "BP-STBL": ["unstable", "mod-stable", "stable"],
}

FEATURES = list(CATEGORICAL_FEATURES) + NUMERIC_FEATURES
COLUMNS = FEATURES + [TARGET]

CLASS_ORDER = ["A", "S", "I"]  # par effectif décroissant
CLASS_LABELS = {
    "A": "A : service général",
    "S": "S : retour à domicile",
    "I": "I : soins intensifs",
}


# --------------------------------------------------------------------------- #
# Téléchargement
# --------------------------------------------------------------------------- #
def download_dataset(force: bool = False) -> None:
    """Télécharge l'archive UCI et en extrait les fichiers .data et .names."""
    if RAW_FILE.exists() and NAMES_FILE.exists() and not force:
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DATASET_URL, timeout=30) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    for target in (RAW_FILE, NAMES_FILE):
        target.write_bytes(archive.read(target.name))


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
def load_raw() -> pd.DataFrame:
    """Charge le jeu de données brut, sans aucune suppression de ligne.

    - les valeurs manquantes (« ? ») deviennent NaN ;
    - les espaces parasites (ex. « A  » au lieu de « A ») sont supprimés ;
    - les attributs catégoriels reçoivent un type `Categorical` ordonné ;
    - COMFORT est converti en entier nullable (Int64).
    """
    download_dataset()
    df = pd.read_csv(RAW_FILE, header=None, names=COLUMNS, na_values="?",
                     skipinitialspace=True, dtype=str)
    df = df.apply(lambda col: col.str.strip()).replace("?", pd.NA)

    for col, levels in CATEGORICAL_FEATURES.items():
        df[col] = pd.Categorical(df[col], categories=levels, ordered=True)
    df["COMFORT"] = pd.to_numeric(df["COMFORT"]).astype("Int64")
    df[TARGET] = pd.Categorical(df[TARGET], categories=CLASS_ORDER)
    return df
