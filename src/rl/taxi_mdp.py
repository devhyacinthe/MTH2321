"""Problème du Taxi (Dietterich, 2000) formalisé comme un MDP fini et déterministe.

Le modèle reproduit l'environnement Taxi-v3 de Gymnasium, cité par l'énoncé :

* état s = (x, y, p, d) : ligne x et colonne y du taxi (0..4), position p du
  passager (0..3 = station R, G, Y, B ; 4 = dans le taxi), destination d (0..3) ;
* 6 actions : Sud, Nord, Est, Ouest, Prendre, Déposer ;
* récompense -1 par pas de temps, +20 pour un dépôt réussi, -10 pour une prise
  ou un dépôt illégal ;
* l'épisode se termine au dépôt réussi, ou est tronqué après 200 pas.

Le MDP étant déterministe, il est entièrement décrit par trois tableaux
(états x actions) : état suivant, récompense et indicateur de fin d'épisode.
Q-Iteration les utilise directement ; Q-Learning n'y accède qu'à travers
l'environnement simulé `TaxiEnv`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# --------------------------------------------------------------------------- #
# Carte : « | » = mur, « : » = passage libre entre deux cases voisines
# --------------------------------------------------------------------------- #
MAP = [
    "+---------+",
    "|R: | : :G|",
    "| : | : : |",
    "| : : : : |",
    "| | : | : |",
    "|Y| : |B: |",
    "+---------+",
]
N_ROWS = N_COLS = 5

STATION_NAMES = ["R", "G", "Y", "B"]
STATION_CELLS = [(0, 0), (0, 4), (4, 0), (4, 3)]  # (ligne, colonne)
IN_TAXI = 4
PASSENGER_NAMES = STATION_NAMES + ["Taxi"]

ACTIONS = ["Sud", "Nord", "Est", "Ouest", "Prendre", "Déposer"]
SOUTH, NORTH, EAST, WEST, PICKUP, DROPOFF = range(len(ACTIONS))

N_PASSENGER = len(PASSENGER_NAMES)  # 5
N_DEST = len(STATION_NAMES)          # 4
N_STATES = N_ROWS * N_COLS * N_PASSENGER * N_DEST  # 500
N_ACTIONS = len(ACTIONS)                           # 6

REWARD_STEP = -1.0
REWARD_SUCCESS = 20.0
REWARD_ILLEGAL = -10.0
MAX_STEPS = 200


# --------------------------------------------------------------------------- #
# Codage des états : (x, y, p, d) <-> entier de 0 à 499
# --------------------------------------------------------------------------- #
def encode(x: int, y: int, p: int, d: int) -> int:
    return ((x * N_COLS + y) * N_PASSENGER + p) * N_DEST + d


def decode(s: int) -> tuple[int, int, int, int]:
    s, d = divmod(int(s), N_DEST)
    s, p = divmod(s, N_PASSENGER)
    x, y = divmod(s, N_COLS)
    return x, y, p, d


# --------------------------------------------------------------------------- #
# Dynamique
# --------------------------------------------------------------------------- #
def can_move(x: int, y: int, action: int) -> bool:
    """Vrai si le déplacement est possible (ni bord de la grille, ni mur)."""
    if action == SOUTH:
        return x < N_ROWS - 1
    if action == NORTH:
        return x > 0
    if action == EAST:
        return MAP[1 + x][2 * y + 2] == ":"
    if action == WEST:
        return MAP[1 + x][2 * y] == ":"
    raise ValueError(f"{action} n'est pas un déplacement")


_MOVES = {SOUTH: (1, 0), NORTH: (-1, 0), EAST: (0, 1), WEST: (0, -1)}


def transition(s: int, a: int) -> tuple[int, float, bool]:
    """Fonction de transition et de récompense : (s, a) -> (s', r, fin)."""
    x, y, p, d = decode(s)
    reward, done = REWARD_STEP, False

    if a in _MOVES:
        if can_move(x, y, a):  # contre un mur, le taxi reste sur place
            dx, dy = _MOVES[a]
            x, y = x + dx, y + dy
    elif a == PICKUP:
        if p != IN_TAXI and (x, y) == STATION_CELLS[p]:
            p = IN_TAXI
        else:
            reward = REWARD_ILLEGAL
    elif a == DROPOFF:
        if p == IN_TAXI and (x, y) == STATION_CELLS[d]:
            p, reward, done = d, REWARD_SUCCESS, True
        elif p == IN_TAXI and (x, y) in STATION_CELLS:
            p = STATION_CELLS.index((x, y))  # dépôt légal à une autre station
        else:
            reward = REWARD_ILLEGAL
    else:
        raise ValueError(f"action inconnue : {a}")

    return encode(x, y, p, d), reward, done


# --------------------------------------------------------------------------- #
# Modèle tabulaire complet
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TaxiMDP:
    """Tableaux (états x actions) du MDP et distribution initiale."""

    next_state: np.ndarray      # int,   (500, 6)
    reward: np.ndarray          # float, (500, 6)
    terminal: np.ndarray        # bool,  (500, 6) : la transition termine l'épisode
    initial_states: np.ndarray  # états de départ possibles (tirés uniformément)

    @property
    def n_states(self) -> int:
        return self.next_state.shape[0]

    @property
    def n_actions(self) -> int:
        return self.next_state.shape[1]


@lru_cache(maxsize=1)
def make_mdp() -> TaxiMDP:
    """Construit les tableaux du MDP en appliquant `transition` à chaque (s, a)."""
    next_state = np.empty((N_STATES, N_ACTIONS), dtype=np.int64)
    reward = np.empty((N_STATES, N_ACTIONS), dtype=np.float64)
    terminal = np.empty((N_STATES, N_ACTIONS), dtype=bool)
    for s in range(N_STATES):
        for a in range(N_ACTIONS):
            next_state[s, a], reward[s, a], terminal[s, a] = transition(s, a)

    # Départ : taxi n'importe où, passager à une station, destination différente
    initial = [encode(x, y, p, d)
               for x in range(N_ROWS) for y in range(N_COLS)
               for p in range(N_DEST) for d in range(N_DEST) if p != d]

    for arr in (next_state, reward, terminal):
        arr.setflags(write=False)
    return TaxiMDP(next_state, reward, terminal, np.array(initial))


def reachable_states(mdp: TaxiMDP) -> tuple[set[int], set[int]]:
    """États atteignables depuis la distribution initiale (parcours en largeur).

    Renvoie (états non terminaux atteignables, états atteints en fin d'épisode).
    """
    seen = set(int(s) for s in mdp.initial_states)
    final: set[int] = set()
    queue = deque(seen)
    while queue:
        s = queue.popleft()
        for a in range(mdp.n_actions):
            s2 = int(mdp.next_state[s, a])
            if mdp.terminal[s, a]:
                final.add(s2)
            elif s2 not in seen:
                seen.add(s2)
                queue.append(s2)
    return seen, final


# --------------------------------------------------------------------------- #
# Environnement simulé (utilisé par Q-Learning et pour évaluer les politiques)
# --------------------------------------------------------------------------- #
class TaxiEnv:
    """Simulateur épisodique : `reset()` puis `step(a)` jusqu'à la fin.

    `step` renvoie (s', r, terminated, truncated) comme Gymnasium :
    `terminated` signale un dépôt réussi (état final du MDP), `truncated`
    l'arrêt forcé après `max_steps` pas (limite de temps, pas un état final).
    """

    def __init__(self, max_steps: int = MAX_STEPS, seed: int | None = None):
        self.mdp = make_mdp()
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.state: int | None = None
        self.t = 0

    def reset(self, state: int | None = None) -> int:
        """Démarre un épisode depuis `state`, ou depuis un état initial tiré au hasard."""
        if state is None:
            state = self.rng.choice(self.mdp.initial_states)
        self.state, self.t = int(state), 0
        return self.state

    def step(self, action: int) -> tuple[int, float, bool, bool]:
        if self.state is None:
            raise RuntimeError("appeler reset() avant step()")
        s = self.state
        s2 = int(self.mdp.next_state[s, action])
        r = float(self.mdp.reward[s, action])
        terminated = bool(self.mdp.terminal[s, action])
        self.t += 1
        truncated = not terminated and self.t >= self.max_steps
        self.state = None if (terminated or truncated) else s2
        return s2, r, terminated, truncated


# --------------------------------------------------------------------------- #
# Affichage texte d'un état
# --------------------------------------------------------------------------- #
def describe(s: int) -> str:
    x, y, p, d = decode(s)
    return (f"taxi en (x={x}, y={y}), passager : {PASSENGER_NAMES[p]}, "
            f"destination : {STATION_NAMES[d]}")


def render(s: int) -> str:
    """Carte en texte : T = taxi (t s'il transporte le passager)."""
    x, y, p, _ = decode(s)
    rows = [list(line) for line in MAP]
    rows[1 + x][2 * y + 1] = "t" if p == IN_TAXI else "T"
    return "\n".join("".join(r) for r in rows) + "\n" + describe(s)
