"""Expériences du Problème 2 : description du MDP et politiques de référence.

Chaque fonction `run_*` correspond à une section du rapport et enregistre
ses tableaux (results/tables/) et figures (results/figures/).
"""

from __future__ import annotations

import pandas as pd

from src.common.plotting import save_figure
from src.common.utils import save_table
from src.rl.evaluation import evaluate_policy, random_policy, summarize_episodes
from src.rl.plots import plot_map
from src.rl.taxi_mdp import (
    ACTIONS, MAX_STEPS, N_DEST, N_PASSENGER, N_STATES, encode, make_mdp,
    reachable_states,
)

# État de la figure de l'énoncé : passager en Y, destination G
EXAMPLE_STATE = encode(2, 1, 2, 1)
RANDOM_REPEATS = 10


def mdp_summary() -> pd.DataFrame:
    """Tailles de l'espace d'états et d'actions."""
    mdp = make_mdp()
    reachable, final = reachable_states(mdp)
    rows = [
        ("États (x, y, p, d)", f"5 × 5 × {N_PASSENGER} × {N_DEST} = {N_STATES}"),
        ("États initiaux", len(mdp.initial_states)),
        ("États non terminaux atteignables", len(reachable)),
        ("États atteints en fin d'épisode", len(final)),
        ("États jamais atteints", N_STATES - len(reachable) - len(final)),
        ("Actions", len(ACTIONS)),
        ("Couples (état, action)", mdp.next_state.size),
        ("Horizon (troncature)", f"{MAX_STEPS} pas"),
    ]
    table = pd.DataFrame(rows, columns=["Grandeur", "Valeur"]).set_index("Grandeur")
    return table.astype(str)


def random_policy_summary(repeats: int = RANDOM_REPEATS, seed: int = 0) -> pd.Series:
    """Politique uniforme : référence basse pour les politiques apprises."""
    episodes = evaluate_policy(random_policy, repeats=repeats, seed=seed)
    return pd.Series(summarize_episodes(episodes), name="Politique aléatoire")


def random_policy_table(repeats: int = RANDOM_REPEATS, seed: int = 0) -> pd.DataFrame:
    """Résumé de la politique aléatoire, mis en forme comme dans le rapport."""
    rand = random_policy_summary(repeats, seed)
    return pd.DataFrame({"Valeur": [
        f"{rand['Épisodes']:.0f}",
        f"{rand['Retour moyen']:.1f} ± {rand['Écart-type du retour']:.1f}",
        f"[{rand['Retour min']:.0f} ; {rand['Retour max']:.0f}]",
        f"{rand['Longueur moyenne']:.1f}",
        f"{100 * rand['Taux de succès']:.1f} %",
    ]}, index=pd.Index(["Épisodes", "Retour moyen ± écart-type",
                        "Retour [min ; max]", "Longueur moyenne (pas)",
                        "Taux de succès"], name="Politique aléatoire"))


def run_mdp_description() -> dict:
    """Section 3.1 : carte, tailles du MDP, politique aléatoire."""
    save_figure(plot_map(EXAMPLE_STATE), "rl_taxi_map")

    summary = mdp_summary()
    save_table(summary, "rl_mdp_summary", align="lr")

    random_table = random_policy_table()
    save_table(random_table, "rl_random_policy", align="lr")
    return {"summary": summary, "random_table": random_table}
