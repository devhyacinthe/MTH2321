"""Préparation des données du Problème 1.

Chaîne de traitement (voir `prepare_dataset`) :
    1. valeurs manquantes : suppression des lignes (défaut) ou imputation par le mode ;
    2. classes trop rares : suppression des classes de moins de `min_class_size`
       patients (une classe à 1 exemple ne peut être à la fois apprise et évaluée,
       et rend impossible un découpage stratifié) ;
    3. encodage ordinal des attributs catégoriels (rang de la modalité).

La standardisation (centrage-réduction) n'est PAS faite ici : elle doit être
ajustée sur l'ensemble d'entraînement uniquement, elle est donc intégrée aux
modèles (étape 3) pour éviter toute fuite d'information du test vers l'entraînement.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.supervised.data import (CATEGORICAL_FEATURES, CLASS_ORDER, FEATURES,
                                 NUMERIC_FEATURES, TARGET, load_raw)


@dataclass(frozen=True)
class PrepConfig:
    missing: str = "drop"      # "drop" : suppression | "impute" : mode de la colonne
    min_class_size: int = 2    # classes plus petites supprimées
    test_size: float = 0.3     # proportion de l'ensemble de test


# --------------------------------------------------------------------------- #
# Étapes élémentaires
# --------------------------------------------------------------------------- #
def handle_missing(df: pd.DataFrame, strategy: str = "drop") -> pd.DataFrame:
    if strategy == "drop":
        return df.dropna().reset_index(drop=True)
    if strategy == "impute":
        # Le mode est calculé sur tout le jeu : acceptable ici car seules 3 valeurs
        # de COMFORT manquent et le mode (10) concerne 65 patients sur 87.
        return df.fillna({c: df[c].mode().iloc[0] for c in FEATURES})
    raise ValueError(f"Stratégie inconnue : {strategy!r}")


def drop_rare_classes(df: pd.DataFrame, min_size: int) -> pd.DataFrame:
    counts = df[TARGET].value_counts()
    kept = [c for c in CLASS_ORDER if counts.get(c, 0) >= min_size]
    out = df[df[TARGET].isin(kept)].copy()
    out[TARGET] = out[TARGET].cat.set_categories(kept)
    return out.reset_index(drop=True)


def encode_ordinal(df: pd.DataFrame) -> pd.DataFrame:
    """Remplace chaque modalité par son rang dans l'ordre naturel (0, 1, 2, ...).

    Le rang est pris parmi les modalités *possibles* (ex. L-O2 : poor=0, fair=1,
    good=2, excellent=3), pour que le codage ne dépende pas de l'échantillon.
    """
    X = pd.DataFrame(index=df.index)
    for col in CATEGORICAL_FEATURES:
        X[col] = df[col].cat.codes.astype(float)
    for col in NUMERIC_FEATURES:
        X[col] = df[col].astype(float)
    return X


def class_counts(y: pd.Series) -> dict[str, int]:
    return {c: int((y == c).sum()) for c in CLASS_ORDER}


# --------------------------------------------------------------------------- #
# Chaîne complète
# --------------------------------------------------------------------------- #
def prepare_dataset(config: PrepConfig = PrepConfig()
                    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Renvoie (X encodé, y, tableau de traçabilité des étapes)."""
    trace = []

    def log(step: str, d: pd.DataFrame) -> None:
        trace.append({"Étape": step, "Patients": len(d), **class_counts(d[TARGET])})

    df = load_raw()
    log("Données brutes", df)
    df = handle_missing(df, config.missing)
    log("Lignes incomplètes supprimées" if config.missing == "drop"
        else "COMFORT imputé (mode)", df)
    df = drop_rare_classes(df, config.min_class_size)
    log(f"Classes de moins de {config.min_class_size} patients supprimées", df)

    X = encode_ordinal(df)
    y = df[TARGET].astype(str).rename(TARGET)
    return X, y, pd.DataFrame(trace).set_index("Étape")


def split(X: pd.DataFrame, y: pd.Series, seed: int, test_size: float = 0.3):
    """Découpage train/test stratifié : mêmes proportions de classes dans les deux."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


# --------------------------------------------------------------------------- #
# Tableaux pour le rapport
# --------------------------------------------------------------------------- #
def encoding_table() -> pd.DataFrame:
    rows = [{"Attribut": col,
             "Codage": ", ".join(f"{m}={i}" for i, m in enumerate(levels))}
            for col, levels in CATEGORICAL_FEATURES.items()]
    rows.append({"Attribut": "COMFORT", "Codage": "valeur entière conservée"})
    return pd.DataFrame(rows).set_index("Attribut")


def split_table(y_train: pd.Series, y_test: pd.Series) -> pd.DataFrame:
    rows = []
    for name, y in (("Entraînement", y_train), ("Test", y_test)):
        counts = class_counts(y)
        rows.append({"Ensemble": name, "Patients": len(y),
                     **{c: counts[c] for c in sorted(set(y), key=CLASS_ORDER.index)},
                     "Proportion de S (%)": 100 * counts["S"] / len(y)})
    return pd.DataFrame(rows).set_index("Ensemble")


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
def run_preparation(config: PrepConfig = PrepConfig(), seed: int = 0) -> dict:
    """Produit les tableaux de la section « préparation » (découpage de la graine 0)."""
    from src.common.utils import save_table

    X, y, trace = prepare_dataset(config)
    X_train, X_test, y_train, y_test = split(X, y, seed, config.test_size)
    splits = split_table(y_train, y_test)

    save_table(trace, "sl_preparation", align="lrrrr")
    save_table(encoding_table(), "sl_encoding", align="ll")
    save_table(splits, "sl_split", float_fmt="{:.1f}")
    return {"X": X, "y": y, "trace": trace, "splits": splits,
            "encoding": encoding_table()}
