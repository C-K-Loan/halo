"""Players: anything that turns a state (or its text observation) into an action."""
from __future__ import annotations

import random

from .oracle import best_action, noisy
from .sim import MOVE_MAX, W, State, validate


class Player:
    name = "player"

    def act(self, state: State, observation: str) -> dict:
        """Return a validated action dict for the active worm."""
        raise NotImplementedError


def _rng(state: State, salt: int) -> random.Random:
    return random.Random(state.seed * 9176 + state.turn * 131 + salt)


class RandomBot(Player):
    """L1: a legal random bazooka shot."""
    name = "L1-random"

    def act(self, state, observation=""):
        r = _rng(state, 1)
        return validate(state, {"weapon": "bazooka", "move": r.randint(-MOVE_MAX, MOVE_MAX),
                                "angle": r.randint(0, 180), "power": r.randint(10, 100)})


class AirOnlyBot(Player):
    """Floor for the shot benchmark: airstrike the nearest enemy while there is one in the bag, else a random shot.
    No aim, no wind, no weapon choice, so any real player has to beat it."""
    name = "air-only"
    allowed = None

    def act(self, state, observation=""):
        me, enemies = state.active(), state.alive(1 - state.team)
        if me and enemies and state.ammo[state.team].get("airstrike", 0) > 0 and (self.allowed is None or "airstrike" in self.allowed):
            e = min(enemies, key=lambda w: abs(w.x - me.x))
            return validate(state, {"weapon": "airstrike", "target": e.x})
        return RandomBot().act(state, observation)


class OracleBot(Player):
    """Oracle with aim noise. sd 0 and all options on is the full oracle."""

    def __init__(self, name, angle_sd=0.0, power_sd=0.0, moves=(0,), special=False, refine=False, style=0.0, allowed=None):
        self.name = name
        self.allowed = allowed          # opt-in weapon set (crater.weaponset); None = every weapon
        self.style = style
        self.angle_sd, self.power_sd = angle_sd, power_sd
        self.moves, self.special, self.refine = moves, special, refine

    def act(self, state, observation=""):
        kw = {} if self.allowed is None else {"allowed": self.allowed}
        _, action = best_action(state, moves=self.moves, refine=self.refine, use_special=self.special,
                                style=self.style, **kw)
        if action["weapon"] == "skip":
            # nothing reachable: walk toward the nearest enemy and lob a shot
            me = state.active()
            enemies = state.alive(1 - state.team)
            if me and enemies:
                e = min(enemies, key=lambda w: abs(w.x - me.x))
                right = e.x > me.x
                action = validate(state, {"weapon": "bazooka", "move": MOVE_MAX if right else -MOVE_MAX,
                                          "angle": 60 if right else 120,
                                          "power": min(100, 30 + abs(e.x - me.x))})
        if self.angle_sd or self.power_sd:
            action = noisy(action, _rng(state, 2), self.angle_sd, self.power_sd)
        return validate(state, action)


def make_bot(level: str, allowed=None) -> Player:
    """The bot ladder. L1 is random, L4 is the full oracle. SHOW is the oracle playing for combos.
    `allowed`: opt-in weapon set (crater.weaponset); the oracle-based bots search only inside it, air-only needs the airstrike in it. None = unchanged."""
    bot = _make_bot(level)
    if allowed is not None:
        if isinstance(bot, OracleBot):
            bot.allowed = tuple(allowed)
        elif isinstance(bot, AirOnlyBot):
            bot.allowed = tuple(allowed)
    return bot


def _make_bot(level: str) -> Player:
    level = level.upper()
    if level == "L1":
        return RandomBot()
    if level == "AIR":
        return AirOnlyBot()
    if level == "L2":
        return OracleBot("L2-wild", angle_sd=8, power_sd=10)
    if level == "L3":
        return OracleBot("L3-steady", angle_sd=2.5, power_sd=4)
    if level == "L4":
        return OracleBot("L4-oracle", moves=(0, -MOVE_MAX, MOVE_MAX, -3, 3), special=True, refine=True)
    if level in ("CALIBRATOR", "H6"):
        from .calibrator import CalibratorBot
        return CalibratorBot()
    if level == "SHOW":
        from .oracle import COMBO_VALUE
        return OracleBot("showman", moves=(0, -MOVE_MAX, MOVE_MAX, -3, 3), special=True, refine=True,
                         style=COMBO_VALUE)
    raise ValueError(f"unknown bot level {level!r} (use L1..L4 or SHOW)")


__all__ = ["Player", "RandomBot", "AirOnlyBot", "OracleBot", "make_bot", "W"]
