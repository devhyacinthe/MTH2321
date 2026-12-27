"""Problème 2 : apprentissage par renforcement sur le Taxi.

Usage (depuis la racine du projet) : python -m scripts.run_rl
"""

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : les figures sont enregistrées en PDF

from src.common.plotting import apply_style  # noqa: E402
from src.rl.experiment import EXAMPLE_STATE, run_mdp_description  # noqa: E402
from src.rl.taxi_mdp import render  # noqa: E402


def title(text: str) -> None:
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")


def main() -> None:
    apply_style()

    title("3.1 Formalisation du problème du Taxi en MDP")
    out = run_mdp_description()
    print(render(EXAMPLE_STATE))
    print()
    print(out["summary"].to_string())
    print()
    print(out["random_table"].to_string())


if __name__ == "__main__":
    main()
