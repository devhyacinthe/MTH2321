"""Utilitaires partagés : chemins du projet, reproductibilité, sauvegarde."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Chemins du projet (indépendants du répertoire courant d'exécution)
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"


def ensure_dirs() -> None:
    """Crée les dossiers de sortie s'ils n'existent pas."""
    for d in (DATA_DIR, FIGURES_DIR, TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Reproductibilité
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    """Fixe la graine de tous les générateurs aléatoires utilisés.

    PyTorch est importé paresseusement : le Problème 2 (RL) n'en dépend pas.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
