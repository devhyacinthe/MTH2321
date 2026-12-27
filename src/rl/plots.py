"""Figures du Problème 2."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

from src.common.plotting import GRID, PALETTE, TEXT, TEXT_SECONDARY
from src.rl.taxi_mdp import (
    IN_TAXI, MAP, N_COLS, N_ROWS, STATION_CELLS, STATION_NAMES, decode,
)

STATION_FILL = "#f2f2f2"


def plot_map(state: int | None = None, ax: plt.Axes | None = None) -> plt.Figure:
    """Carte 5 x 5 : murs en trait épais, stations grisées.

    Si `state` est fourni, le taxi, le passager et la destination y sont placés.
    Axe horizontal = colonne y, axe vertical = ligne x (0 en haut).
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
    else:
        fig = ax.figure
    ax.grid(False)
    ax.set_aspect("equal")

    for (x, y), name in zip(STATION_CELLS, STATION_NAMES):
        ax.add_patch(Rectangle((y, x), 1, 1, facecolor=STATION_FILL, edgecolor="none"))
        ax.text(y + 0.1, x + 0.12, name, ha="left", va="top", fontsize=11,
                fontweight="bold", color=TEXT)

    # Séparations entre cases : trait fin si passage libre, épais si mur
    for x in range(N_ROWS):
        for y in range(N_COLS - 1):
            wall = MAP[1 + x][2 * y + 2] == "|"
            ax.plot([y + 1, y + 1], [x, x + 1], color=TEXT if wall else GRID,
                    lw=3 if wall else 0.8, solid_capstyle="projecting" if wall else "butt",
                    zorder=3 if wall else 1)
    for x in range(1, N_ROWS):
        ax.plot([0, N_COLS], [x, x], color=GRID, lw=0.8, zorder=1)
    ax.add_patch(Rectangle((0, 0), N_COLS, N_ROWS, fill=False, edgecolor=TEXT,
                           lw=3, zorder=3, clip_on=False))

    if state is not None:
        tx, ty, p, d = decode(state)
        dx, dy = STATION_CELLS[d]
        ax.add_patch(Rectangle((dy + 0.08, dx + 0.08), 0.84, 0.84, fill=False,
                               edgecolor=PALETTE[2], lw=2.5, zorder=4))
        ax.add_patch(FancyBboxPatch((ty + 0.25, tx + 0.3), 0.5, 0.4,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=PALETTE[0], edgecolor="white",
                                    lw=2, zorder=5))
        if p != IN_TAXI:
            px, py = STATION_CELLS[p]
            ax.scatter(py + 0.7, px + 0.7, s=90, color=PALETTE[1],
                       edgecolor="white", lw=2, zorder=6)
        handles = [
            Line2D([], [], marker="s", ls="", ms=9, color=PALETTE[0],
                   label="Taxi" + (" (avec le passager)" if p == IN_TAXI else "")),
            Line2D([], [], marker="s", ls="", ms=10, mfc="none", mew=2,
                   color=PALETTE[2], label="Destination"),
        ]
        if p != IN_TAXI:
            handles.insert(1, Line2D([], [], marker="o", ls="", ms=8,
                                     color=PALETTE[1], label="Passager"))
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02),
                  ncol=len(handles), handletextpad=0.3, columnspacing=1.2)

    ax.set_xlim(0, N_COLS)
    ax.set_ylim(N_ROWS, 0)
    ax.set_xticks([y + 0.5 for y in range(N_COLS)], range(N_COLS))
    ax.set_yticks([x + 0.5 for x in range(N_ROWS)], range(N_ROWS))
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("colonne y", color=TEXT_SECONDARY)
    ax.set_ylabel("ligne x", color=TEXT_SECONDARY)
    ax.tick_params(length=0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    return fig
