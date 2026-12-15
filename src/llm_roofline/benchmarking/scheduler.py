"""Run ordering for the two benchmarking protocols.

Protocol A (naive)      : configs in fixed order; all repetitions of a config back to back.
Protocol B (controlled) : ``reps`` experimental *blocks*; each block runs every config once.
                          Order inside a block is a seeded shuffle, and odd blocks run the reverse of
                          the previous block's order (A B ... / ... B A, i.e. ABBA counterbalancing) so
                          slow drift (thermal ramp, clock decay) is spread evenly over configs instead of
                          being confounded with config identity.  Blocks keep pairs for paired statistics.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .sweep import ConfigPoint


@dataclass(frozen=True)
class ScheduledRun:
    position: int
    block_id: int
    rep: int
    config: ConfigPoint


def naive_schedule(configs: list[ConfigPoint], reps: int) -> list[ScheduledRun]:
    out = []
    for ci, c in enumerate(configs):
        for r in range(reps):
            out.append(ScheduledRun(len(out), ci, r, c))
    return out


def controlled_schedule(configs: list[ConfigPoint], reps: int, seed: int = 0) -> list[ScheduledRun]:
    rng = random.Random(seed)
    order = list(configs)
    out = []
    for r in range(reps):
        if r % 2 == 0:
            rng.shuffle(order)       # fresh random order every pair of blocks
            block = list(order)
        else:
            block = list(reversed(order))
        out += [ScheduledRun(len(out) + i, r, r, c) for i, c in enumerate(block)]
    return out


def make_schedule(protocol: str, configs: list[ConfigPoint], reps: int, seed: int = 0) -> list[ScheduledRun]:
    if protocol == "naive":
        return naive_schedule(configs, reps)
    if protocol == "controlled":
        return controlled_schedule(configs, reps, seed)
    raise ValueError(f"unknown protocol {protocol!r}")
