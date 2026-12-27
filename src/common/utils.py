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


# --------------------------------------------------------------------------- #
# Export des tableaux (CSV + LaTeX booktabs)
# --------------------------------------------------------------------------- #
# L'ordre compte : « $ » est échappé avant l'insertion de formules mathématiques.
_LATEX_SPECIAL = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$",
                  "χ²": r"$\chi^2$", "±": r"$\pm$",
                  "×": r"$\times$"}


def _latex_escape(value) -> str:
    text = str(value)
    for char, repl in _LATEX_SPECIAL.items():
        text = text.replace(char, repl)
    return text


def save_table(df: "pd.DataFrame", name: str, index: bool = True,
               float_fmt: str = "{:.3f}", align: str | None = None,
               group_first_col: bool = False) -> None:
    """Enregistre `df` dans results/tables/<name>.csv et <name>.tex.

    Le fichier .tex ne contient que l'environnement `tabular` (style booktabs) :
    la légende et le label restent dans le rapport, au plus près du texte.
    `group_first_col` : la 1re colonne n'est écrite qu'au début de chaque groupe
    de lignes, séparé du précédent par un filet.
    """
    ensure_dirs()
    df.to_csv(TABLES_DIR / f"{name}.csv", index=index)

    table = df.reset_index() if index else df
    if align is None:
        align = "l" + "r" * (table.shape[1] - 1)

    def fmt(v) -> str:
        if isinstance(v, float):
            return "--" if v != v else float_fmt.format(v)  # v != v <=> NaN
        return _latex_escape(v)

    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(_latex_escape(c) for c in table.columns) + r" \\",
             r"\midrule"]
    previous = None
    for row in table.itertuples(index=False):
        cells = [fmt(v) for v in row]
        if group_first_col:
            if row[0] == previous:
                cells[0] = ""
            elif previous is not None:
                lines.append(r"\midrule")
            previous = row[0]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n",
                                           encoding="utf-8")
