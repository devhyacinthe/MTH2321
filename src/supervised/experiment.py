"""Protocole expérimental du Problème 1 : 10 exécutions, métriques, analyses.

Exécution r (r = 0..9) :
    - découpage stratifié 70/30 avec la graine r (un découpage différent par exécution) ;
    - TOUS les modèles sont entraînés sur le même ensemble d'entraînement et
      évalués sur le même ensemble de test : la comparaison est appariée ;
    - la graine r initialise aussi les poids du DNN.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.preprocessing import StandardScaler

from src.common.plotting import PALETTE, TEXT_SECONDARY, apply_style, plt, save_figure
from src.common.utils import save_table
from src.supervised.data import CLASS_ORDER
from src.supervised.models import (DNNClassifier, MODELS, make_dnn,
                                   make_logistic_regression)
from src.supervised.preprocessing import PrepConfig, prepare_dataset, split

N_RUNS = 10
METRICS = ["Accuracy", "F1-macro", "Rappel S"]
# Comparaisons appariées : les deux modèles entre eux, puis chacun face au classifieur trivial
BASELINE = "Classe majoritaire"
PAIRS = [("Régression logistique", "DNN"),
         ("Régression logistique", BASELINE),
         ("DNN", BASELINE)]
SHORT = {"Régression logistique": "RL", "DNN": "DNN", BASELINE: "Trivial"}


# --------------------------------------------------------------------------- #
# Évaluation
# --------------------------------------------------------------------------- #
def evaluate(model, X_tr, y_tr, X_te, y_te) -> tuple[dict, np.ndarray]:
    """Entraîne `model` et renvoie ses métriques sur le test (+ accuracy d'entraînement)."""
    start = time.perf_counter()
    model.fit(X_tr, y_tr)
    fit_time = time.perf_counter() - start
    pred = model.predict(X_te)
    labels = [c for c in CLASS_ORDER if c in set(y_tr) | set(y_te)]
    scores = {
        "Accuracy": accuracy_score(y_te, pred),
        # F1 moyen non pondéré sur les classes : chaque classe compte autant
        "F1-macro": f1_score(y_te, pred, labels=labels, average="macro", zero_division=0),
        # proportion des patients S (retour à domicile) correctement identifiés
        "Rappel S": recall_score(y_te, pred, labels=["S"], average="macro", zero_division=0),
        "Accuracy (entraînement)": accuracy_score(y_tr, model.predict(X_tr)),
        "Temps d'entraînement (ms)": 1000 * fit_time,
    }
    return scores, confusion_matrix(y_te, pred, labels=labels)


def run_experiments(models: dict[str, Callable] = MODELS,
                    config: PrepConfig = PrepConfig(),
                    n_runs: int = N_RUNS) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Renvoie (une ligne par exécution et par modèle, matrices de confusion cumulées)."""
    X, y, _ = prepare_dataset(config)
    rows, confusions = [], {}
    # Échauffement non chronométré : le 1er appel à PyTorch inclut son initialisation,
    # ce qui fausserait le temps d'entraînement mesuré à la 1re exécution.
    X_tr, _, y_tr, _ = split(X, y, seed=0, test_size=config.test_size)
    for factory in models.values():
        factory(0).fit(X_tr, y_tr)

    for run in range(n_runs):
        X_tr, X_te, y_tr, y_te = split(X, y, seed=run, test_size=config.test_size)
        for name, factory in models.items():
            scores, cm = evaluate(factory(run), X_tr, y_tr, X_te, y_te)
            rows.append({"Modèle": name, "Exécution": run + 1, **scores})
            confusions[name] = confusions.get(name, 0) + cm
    return pd.DataFrame(rows), confusions


# --------------------------------------------------------------------------- #
# Synthèse
# --------------------------------------------------------------------------- #
def summarize(results: pd.DataFrame, columns: list[str] | None = None,
              digits: int = 3) -> pd.DataFrame:
    """Moyenne ± écart-type de chaque métrique sur les exécutions, par modèle."""
    columns = columns or METRICS + ["Accuracy (entraînement)", "Temps d'entraînement (ms)"]
    order = list(dict.fromkeys(results["Modèle"]))
    stats = results.groupby("Modèle", sort=False)[columns].agg(["mean", "std"])

    def fmt(col: str, model: str) -> str:
        d = 1 if "ms" in col else digits
        return f"{stats.loc[model, (col, 'mean')]:.{d}f} ± {stats.loc[model, (col, 'std')]:.{d}f}"

    return pd.DataFrame({c: [fmt(c, m) for m in order] for c in columns},
                        index=pd.Index(order, name="Modèle"))


def per_run_table(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Tableau exécutions x modèles pour une métrique."""
    order = list(dict.fromkeys(results["Modèle"]))
    return results.pivot(index="Exécution", columns="Modèle", values=metric)[order]


def paired_comparison(results: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Compare a et b exécution par exécution : victoires, écart moyen, test de Wilcoxon.

    Le test des rangs signés de Wilcoxon est adapté à des mesures appariées
    (même découpage pour les deux modèles) et ne suppose pas la normalité.
    """
    rows = []
    for metric in METRICS:
        t = per_run_table(results, metric)
        diff = t[a] - t[b]
        p_value = wilcoxon(t[a], t[b]).pvalue if (diff != 0).any() else 1.0
        rows.append({"Comparaison": f"{SHORT.get(a, a)} - {SHORT.get(b, b)}",
                     "Métrique": metric,
                     "Écart moyen": diff.mean(),
                     "V / É / D":
                         f"{(diff > 0).sum()} / {(diff == 0).sum()} / {(diff < 0).sum()}",
                     "p-valeur (Wilcoxon)": p_value})
    return pd.DataFrame(rows).set_index(["Comparaison", "Métrique"])


# --------------------------------------------------------------------------- #
# Diagnostic du DNN : courbes d'apprentissage
# --------------------------------------------------------------------------- #
def dnn_learning_curves(config: PrepConfig = PrepConfig(), n_runs: int = N_RUNS) -> dict:
    """Pertes d'entraînement et de test du DNN, époque par époque, pour chaque exécution."""
    X, y, _ = prepare_dataset(config)
    train, val = [], []
    for run in range(n_runs):
        X_tr, X_te, y_tr, y_te = split(X, y, seed=run, test_size=config.test_size)
        scaler = StandardScaler().fit(X_tr)
        dnn = DNNClassifier(seed=run).fit(scaler.transform(X_tr), y_tr,
                                          eval_set=(scaler.transform(X_te), y_te))
        train.append(dnn.history_["train_loss"])
        val.append(dnn.history_["val_loss"])
    return {"train": np.array(train), "val": np.array(val)}


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_runs(results: pd.DataFrame) -> plt.Figure:
    """Score de chaque modèle à chaque exécution (une ligne par modèle)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
    for ax, metric in zip(axes, ["Accuracy", "F1-macro"]):
        table = per_run_table(results, metric)
        # Le classifieur trivial est (quasi) constant : tracé comme ligne de référence
        base = table.pop(BASELINE)
        ax.plot(table.index, base, color=TEXT_SECONDARY, linestyle="--", linewidth=1.2,
                label=f"{BASELINE} (moy. {base.mean():.3f})")
        for (name, values), color, marker in zip(table.items(), PALETTE, "os"):
            ax.plot(table.index, values, color=color, marker=marker, markersize=6,
                    linewidth=2, label=f"{name} (moy. {values.mean():.3f})")
        ax.set_title(metric)
        ax.set_xlabel("Exécution (découpage)")
        ax.set_xticks(table.index)
        ax.set_ylim(0, 1)
        ax.legend(loc="lower left", fontsize=8)
    return fig


def plot_confusions(confusions: dict[str, np.ndarray], models: list[str]) -> plt.Figure:
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3))
    vmax = max(confusions[m].max() for m in models)  # échelle commune : comparables
    for ax, name in zip(np.atleast_1d(axes), models):
        cm = confusions[name]
        labels = CLASS_ORDER[:cm.shape[0]]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=11,
                        color="white" if cm[i, j] > vmax / 2 else "#1f1f1f")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Classe prédite")
        ax.set_ylabel("Classe réelle")
        ax.set_title(name)
        ax.grid(False)
    fig.tight_layout()
    return fig


def plot_learning_curves(curves: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    epochs = np.arange(1, curves["train"].shape[1] + 1)
    for key, color, label in (("train", PALETTE[0], "Entraînement"),
                              ("val", PALETTE[1], "Test")):
        mean, std = curves[key].mean(axis=0), curves[key].std(axis=0)
        ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
        ax.plot(epochs, mean, color=color, linewidth=2, label=label)
    best = int(curves["val"].mean(axis=0).argmin())
    ax.axvline(best + 1, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(best + 6, ax.get_ylim()[1] * 0.92, f"minimum de la perte de test\n(époque {best + 1})",
            color=TEXT_SECONDARY, fontsize=8, va="top")
    ax.set_xlabel("Époque")
    ax.set_ylabel("Entropie croisée")
    ax.legend(loc="center right")
    return fig


# --------------------------------------------------------------------------- #
# Analyses complémentaires
# --------------------------------------------------------------------------- #
def complementary_experiments() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Trois variantes pour étayer l'analyse :
    - DNN fortement régularisé (1 couche de 8 neurones, dropout 0,5, weight decay 0,1,
      100 époques) : que devient le DNN quand on l'empêche de surapprendre ?
    - régression logistique pondérée (class_weight="balanced") : on force le modèle
      à prédire la classe minoritaire S ;
    - problème à 3 classes : COMFORT imputé, la classe I garde ses 2 patients.
    """
    variants = {
        "DNN fortement régularisé": lambda s: make_dnn(
            s, hidden=(8,), dropout=0.5, weight_decay=1e-1, epochs=100),
        "Régression logistique pondérée": lambda s: make_logistic_regression(s)
            .set_params(logisticregression__class_weight="balanced"),
    }
    res_w, _ = run_experiments(variants)
    res_3, conf_3 = run_experiments(config=PrepConfig(missing="impute"))
    res_3["Modèle"] = res_3["Modèle"] + " (3 classes)"
    table = summarize(pd.concat([res_w, res_3]), columns=METRICS)
    return table, conf_3


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
def run_supervised_experiments() -> dict:
    apply_style()
    results, confusions = run_experiments()
    summary = summarize(results)
    acc_runs = per_run_table(results, "Accuracy")
    f1_runs = per_run_table(results, "F1-macro")
    paired = pd.concat([paired_comparison(results, a, b) for a, b in PAIRS])
    curves = dnn_learning_curves()
    complementary, conf_3 = complementary_experiments()

    save_table(summary, "sl_summary", align="lccccc")
    save_table(acc_runs, "sl_runs_accuracy")
    save_table(f1_runs, "sl_runs_f1")
    save_table(paired, "sl_paired", align="llrcr", group_first_col=True)
    save_table(complementary, "sl_complementary", align="lccc")

    save_figure(plot_runs(results), "sl_runs")
    save_figure(plot_confusions(confusions, ["Régression logistique", "DNN"]),
                "sl_confusion")
    save_figure(plot_learning_curves(curves), "sl_dnn_learning_curve")

    return {"results": results, "summary": summary, "accuracy_runs": acc_runs,
            "f1_runs": f1_runs, "paired": paired, "confusions": confusions,
            "curves": curves, "complementary": complementary, "confusions_3": conf_3}
