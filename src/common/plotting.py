"""Style graphique commun à toutes les figures du rapport.

Palette catégorielle : 3 premières couleurs d'une palette validée pour les
daltonismes (deutéranopie, protanopie, tritanopie). Leur contraste avec le fond
blanc étant < 3:1, les figures portent toujours des étiquettes ou une légende :
l'identité d'une série n'est jamais portée par la couleur seule.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from src.common.utils import FIGURES_DIR, ensure_dirs

# Couleurs catégorielles, dans un ordre fixe (jamais recyclées)
PALETTE = ["#257de0", "#f47230", "#00b894"]
TEXT = "#1f1f1f"
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e6e6e6"


def apply_style() -> None:
    """Style sobre : grille discrète, axes légers, police lisible à l'impression."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelcolor": TEXT,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT,
        "legend.frameon": False,
    })


def save_figure(fig: plt.Figure, name: str) -> None:
    """Enregistre la figure en PDF (vectoriel, pour LaTeX) dans results/figures/."""
    ensure_dirs()
    fig.savefig(FIGURES_DIR / f"{name}.pdf")
    plt.close(fig)
