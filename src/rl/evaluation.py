"""Évaluation d'une politique sur l'environnement Taxi : retour (somme des
récompenses non actualisée), longueur des épisodes et taux de succès."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.rl.taxi_mdp import MAX_STEPS, N_ACTIONS, TaxiEnv, make_mdp

# Une politique associe une action à un état ; le générateur aléatoire permet
# les politiques stochastiques (aléatoire, epsilon-greedy).
Policy = Callable[[int, np.random.Generator], int]


def random_policy(state: int, rng: np.random.Generator) -> int:
    """Politique uniforme sur les 6 actions."""
    return int(rng.integers(N_ACTIONS))


def greedy_policy(q: np.ndarray) -> Policy:
    """Politique gloutonne associée à une table Q (premier maximum en cas d'égalité)."""
    actions = np.argmax(q, axis=1)
    return lambda state, rng: int(actions[state])


def run_episode(env: TaxiEnv, policy: Policy, start: int | None = None,
                ) -> tuple[float, int, bool]:
    """Joue un épisode ; renvoie (retour, nombre de pas, dépôt réussi)."""
    s = env.reset(start)
    total = 0.0
    while True:
        s, r, terminated, truncated = env.step(policy(s, env.rng))
        total += r
        if terminated or truncated:
            return total, env.t, terminated


def evaluate_policy(policy: Policy, repeats: int = 1, seed: int = 0,
                    max_steps: int = MAX_STEPS) -> pd.DataFrame:
    """Joue `repeats` épisodes depuis chacun des 300 états initiaux.

    Partir de tous les états initiaux (plutôt que d'en tirer au hasard) donne
    le retour moyen exact d'une politique déterministe sous la distribution
    initiale uniforme ; `repeats` > 1 n'est utile que pour une politique
    stochastique.
    """
    env = TaxiEnv(max_steps=max_steps, seed=seed)
    rows = []
    for _ in range(repeats):
        for start in make_mdp().initial_states:
            ret, length, success = run_episode(env, policy, int(start))
            rows.append({"start": int(start), "return": ret,
                         "length": length, "success": success})
    return pd.DataFrame(rows)


def summarize_episodes(episodes: pd.DataFrame) -> dict[str, float]:
    """Statistiques d'un ensemble d'épisodes."""
    return {
        "Épisodes": len(episodes),
        "Retour moyen": episodes["return"].mean(),
        "Écart-type du retour": episodes["return"].std(),
        "Retour min": episodes["return"].min(),
        "Retour max": episodes["return"].max(),
        "Longueur moyenne": episodes["length"].mean(),
        "Taux de succès": episodes["success"].mean(),
    }
