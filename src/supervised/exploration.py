"""Analyse exploratoire du jeu de données Post-Operative Patient.

Chaque fonction renvoie un objet (DataFrame ou dict) ; les figures et tableaux
sont produits par `run_exploration`, appelée depuis scripts/run_supervised.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from src.common.plotting import PALETTE, TEXT_SECONDARY, apply_style, plt, save_figure
from src.common.utils import save_table
from src.supervised.data import (CATEGORICAL_FEATURES, CLASS_LABELS, CLASS_ORDER,
                                 FEATURES, TARGET, load_raw)


# --------------------------------------------------------------------------- #
# Statistiques descriptives
# --------------------------------------------------------------------------- #
def attribute_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par attribut : modalités possibles / observées, manquants, mode."""
    rows = []
    for col in FEATURES:
        s = df[col]
        possible = len(CATEGORICAL_FEATURES[col]) if col in CATEGORICAL_FEATURES else "--"
        mode = s.mode().iloc[0]
        rows.append({
            "Attribut": col,
            "Type": "ordinal" if col in CATEGORICAL_FEATURES else "entier",
            "Modalités possibles": possible,
            "Modalités observées": s.nunique(),
            "Manquants": int(s.isna().sum()),
            "Mode": f"{mode} ({(s == mode).sum()})",
        })
    return pd.DataFrame(rows).set_index("Attribut")


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts = df[TARGET].value_counts().reindex(CLASS_ORDER)
    return pd.DataFrame({"Effectif": counts,
                         "Proportion (%)": 100 * counts / counts.sum()})


def cramers_v(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """V de Cramér et p-valeur du test du χ² d'indépendance entre x et y.

    Avec 90 observations, beaucoup d'effectifs théoriques sont < 5 : la
    p-valeur est donc indicative ; le V de Cramér (dans [0, 1]) sert surtout
    à classer les attributs par force d'association avec la classe.
    """
    table = pd.crosstab(x, y)
    table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
    chi2, p_value, _, _ = chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))), float(p_value)


def association_with_target(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in FEATURES:
        sub = df[[col, TARGET]].dropna()
        v, p = cramers_v(sub[col].astype(str), sub[TARGET].astype(str))
        rows.append({"Attribut": col, "V de Cramér": v, "p-valeur (χ²)": p})
    return (pd.DataFrame(rows).set_index("Attribut")
            .sort_values("V de Cramér", ascending=False))


def duplicate_analysis(df: pd.DataFrame) -> dict[str, float]:
    """Mesure la redondance et les contradictions du jeu de données.

    Deux patients ayant exactement les mêmes attributs mais des classes
    différentes ne peuvent pas être tous deux bien classés par AUCUN modèle :
    on en déduit une borne supérieure de l'accuracy atteignable sur ces données
    (chaque groupe de profils identiques est prédit par sa classe majoritaire).
    """
    key = df[FEATURES].astype(str).fillna("NA").agg("|".join, axis=1)
    groups = df.groupby(key, observed=True)[TARGET]
    n_classes = groups.nunique()
    conflicting = n_classes[n_classes > 1].index
    best_correct = groups.agg(lambda s: s.value_counts().max()).sum()
    majority = df[TARGET].value_counts().max()
    return {
        "Patients": len(df),
        "Profils distincts": int(key.nunique()),
        "Patients partageant leur profil": int(key.duplicated(keep=False).sum()),
        "Profils contradictoires": int(len(conflicting)),
        "Patients dans un profil contradictoire": int(key.isin(conflicting).sum()),
        "Accuracy maximale atteignable (%)": 100 * best_correct / len(df),
        "Accuracy classe majoritaire (%)": 100 * majority / len(df),
    }


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_class_distribution(dist: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 1.9))
    labels = [CLASS_LABELS[c] for c in dist.index][::-1]
    values = dist["Effectif"].to_numpy()[::-1]
    pct = dist["Proportion (%)"].to_numpy()[::-1]
    ax.barh(labels, values, color=PALETTE[0], height=0.6)
    for y, (v, p) in enumerate(zip(values, pct)):
        ax.text(v + 1, y, f"{v}  ({p:.1f} %)", va="center", color=TEXT_SECONDARY)
    ax.set_xlabel("Nombre de patients")
    ax.set_xlim(0, values.max() * 1.25)
    ax.grid(axis="y", visible=False)
    return fig


def plot_attributes_by_class(df: pd.DataFrame) -> plt.Figure:
    """Pour chaque attribut : effectif de chaque modalité, ventilé par classe."""
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.6))
    for ax, col in zip(axes.flat, FEATURES):
        ct = pd.crosstab(df[col], df[TARGET], dropna=False).reindex(columns=CLASS_ORDER,
                                                                    fill_value=0)
        if col in CATEGORICAL_FEATURES:
            ct = ct.reindex(CATEGORICAL_FEATURES[col], fill_value=0)
        labels = [str(i) for i in ct.index]
        left = np.zeros(len(ct))
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(-0.5, len(labels) - 0.5)
        for cls, color in zip(CLASS_ORDER, PALETTE):
            counts = ct[cls].to_numpy()
            pos = counts > 0  # pas de segment de largeur nulle (trait parasite)
            ax.barh(np.flatnonzero(pos), counts[pos], left=left[pos], color=color,
                    height=0.65, edgecolor="white", linewidth=1,
                    label=CLASS_LABELS[cls])
            left += counts
        for y, total in enumerate(left):
            ax.text(total + 1, y, str(int(total)), va="center", fontsize=8,
                    color=TEXT_SECONDARY)
        ax.set_title(col)
        ax.set_xlim(0, 95)
        ax.grid(axis="y", visible=False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def plot_association(assoc: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    data = assoc.iloc[::-1]
    ax.barh(data.index, data["V de Cramér"], color=PALETTE[0], height=0.6)
    for y, v in enumerate(data["V de Cramér"]):
        ax.text(v + 0.005, y, f"{v:.2f}", va="center", color=TEXT_SECONDARY)
    ax.set_xlabel("V de Cramér avec la classe ADM-DECS")
    ax.set_xlim(0, max(0.5, data["V de Cramér"].max() * 1.2))
    ax.grid(axis="y", visible=False)
    return fig


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
def run_exploration() -> dict:
    """Produit toutes les figures et tableaux de la section « exploration »."""
    apply_style()
    df = load_raw()

    summary = attribute_summary(df)
    dist = class_distribution(df)
    assoc = association_with_target(df)
    dup = duplicate_analysis(df)

    save_table(summary, "sl_attributes", align="lccccl")
    save_table(dist, "sl_class_distribution", float_fmt="{:.1f}")
    save_table(assoc, "sl_association", float_fmt="{:.3f}")
    # dtype=object : les entiers restent des entiers (pas de « 90.0 »)
    save_table(pd.DataFrame({"Valeur": pd.Series(dup, dtype=object)})
               .rename_axis("Indicateur"), "sl_duplicates", float_fmt="{:.1f}")

    save_figure(plot_class_distribution(dist), "sl_class_distribution")
    save_figure(plot_attributes_by_class(df), "sl_attributes_by_class")
    save_figure(plot_association(assoc), "sl_association")

    return {"summary": summary, "distribution": dist,
            "association": assoc, "duplicates": dup}
