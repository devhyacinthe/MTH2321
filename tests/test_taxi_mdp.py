"""Tests du MDP Taxi : codage des états, murs, récompenses, fin d'épisode.

Lancer depuis la racine du projet : python -m pytest
"""

import numpy as np
import pytest

from src.rl.evaluation import run_episode
from src.rl.taxi_mdp import (
    DROPOFF, EAST, IN_TAXI, MAX_STEPS, N_ACTIONS, N_STATES, NORTH, PICKUP,
    REWARD_ILLEGAL, REWARD_STEP, REWARD_SUCCESS, SOUTH, WEST, TaxiEnv,
    can_move, decode, encode, make_mdp, reachable_states, transition,
)

R, G, Y, B = range(4)


def test_encode_decode_bijection():
    codes = {encode(x, y, p, d) for x in range(5) for y in range(5)
             for p in range(5) for d in range(4)}
    assert codes == set(range(N_STATES))
    for s in range(N_STATES):
        assert encode(*decode(s)) == s


@pytest.mark.parametrize("x, y, action, expected", [
    (0, 0, EAST, True),    # R -> (0,1) : passage libre
    (0, 1, EAST, False),   # mur entre les colonnes 1 et 2 (lignes 0 et 1)
    (1, 1, EAST, False),
    (2, 1, EAST, True),    # ligne 2 : aucun mur
    (3, 0, EAST, False),   # mur entre les colonnes 0 et 1 (lignes 3 et 4)
    (4, 0, EAST, False),
    (4, 2, EAST, False),   # mur entre les colonnes 2 et 3 (lignes 3 et 4)
    (4, 3, WEST, False),
    (0, 4, EAST, False),   # bords de la grille
    (0, 2, NORTH, False),
    (4, 2, SOUTH, False),
    (2, 0, WEST, False),
])
def test_walls(x, y, action, expected):
    assert can_move(x, y, action) is expected


def test_bumping_into_wall_costs_one_step():
    s = encode(0, 1, R, G)
    assert transition(s, EAST) == (s, REWARD_STEP, False)


def test_pickup():
    assert transition(encode(4, 0, Y, G), PICKUP) == (
        encode(4, 0, IN_TAXI, G), REWARD_STEP, False)
    s = encode(2, 2, Y, G)                       # taxi loin du passager
    assert transition(s, PICKUP) == (s, REWARD_ILLEGAL, False)
    s = encode(4, 0, IN_TAXI, G)                 # passager déjà à bord
    assert transition(s, PICKUP) == (s, REWARD_ILLEGAL, False)


def test_dropoff():
    # à la destination : succès, fin de l'épisode
    assert transition(encode(0, 4, IN_TAXI, G), DROPOFF) == (
        encode(0, 4, G, G), REWARD_SUCCESS, True)
    # à une autre station : dépôt légal, le passager y attend de nouveau
    assert transition(encode(4, 3, IN_TAXI, G), DROPOFF) == (
        encode(4, 3, B, G), REWARD_STEP, False)
    # hors station, ou sans passager : illégal
    for s in (encode(2, 2, IN_TAXI, G), encode(0, 4, Y, G)):
        assert transition(s, DROPOFF) == (s, REWARD_ILLEGAL, False)


def test_tables_match_transition_function():
    mdp = make_mdp()
    assert mdp.next_state.shape == (N_STATES, N_ACTIONS)
    rng = np.random.default_rng(0)
    for s, a in zip(rng.integers(N_STATES, size=200), rng.integers(N_ACTIONS, size=200)):
        assert transition(int(s), int(a)) == (
            mdp.next_state[s, a], mdp.reward[s, a], mdp.terminal[s, a])
    # seule l'action Déposer peut terminer un épisode
    assert not mdp.terminal[:, :DROPOFF].any()


def test_state_space_sizes():
    mdp = make_mdp()
    assert len(mdp.initial_states) == 300
    reachable, final = reachable_states(mdp)
    assert len(reachable) == 400      # 25 cases x 16 couples (passager, destination)
    assert len(final) == 4            # taxi et passager à la destination


def test_hand_written_optimal_episode():
    # Passager en R, destination G, taxi en R : 8 déplacements + prise + dépôt
    plan = [PICKUP, SOUTH, SOUTH, EAST, EAST, EAST, EAST, NORTH, NORTH, DROPOFF]
    actions = iter(plan)
    ret, length, success = run_episode(TaxiEnv(), lambda s, rng: next(actions),
                                       start=encode(0, 0, R, G))
    assert (ret, length, success) == (9 * REWARD_STEP + REWARD_SUCCESS, 10, True)


def test_truncation_after_max_steps():
    env = TaxiEnv()
    env.reset(encode(2, 2, R, G))
    for t in range(1, MAX_STEPS + 1):
        _, _, terminated, truncated = env.step(NORTH if t % 2 else SOUTH)
        assert not terminated
        assert truncated is (t == MAX_STEPS)
    with pytest.raises(RuntimeError):
        env.step(NORTH)
