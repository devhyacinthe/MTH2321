"""Problème 1 — Apprentissage supervisé (Post-Operative Patient).

Usage (depuis la racine du projet) :
    python -m scripts.run_supervised
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # rendu sans fenêtre : les figures sont seulement enregistrées

import pandas as pd  # noqa: E402

from src.supervised.experiment import run_supervised_experiments  # noqa: E402
from src.supervised.exploration import run_exploration  # noqa: E402
from src.supervised.preprocessing import run_preparation  # noqa: E402


def title(text: str) -> None:
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def main() -> None:
    pd.set_option("display.width", 120)

    title("1. Exploration du jeu de données")
    expl = run_exploration()
    print(expl["summary"], "\n")
    print(expl["distribution"].round(1), "\n")
    print(expl["association"].round(3), "\n")
    for k, v in expl["duplicates"].items():
        print(f"  {k:<42} {v:.1f}" if isinstance(v, float) else f"  {k:<42} {v}")

    title("2. Préparation des données")
    prep = run_preparation()
    print(prep["trace"], "\n")
    print(prep["encoding"], "\n")
    print(prep["splits"].round(1), "\n")
    print("Aperçu de X encodé :\n", prep["X"].head())

    title("3. Modèles : 10 exécutions (régression logistique vs DNN)")
    exp = run_supervised_experiments()
    print(exp["summary"], "\n")
    print("Accuracy par exécution :\n", exp["accuracy_runs"].round(3), "\n")
    print("F1-macro par exécution :\n", exp["f1_runs"].round(3), "\n")
    print(exp["paired"].round(3), "\n")
    print("Analyses complémentaires :\n", exp["complementary"], "\n")
    for name, cm in exp["confusions"].items():
        print(f"Matrice de confusion cumulée — {name} :\n{cm}")

    print("\nFigures et tableaux enregistrés dans results/.")


if __name__ == "__main__":
    main()
