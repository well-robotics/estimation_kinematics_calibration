r"""
The C++ driver (cpp/examples/driver.cpp): both kernels from C++ alone, on m = 4 and m = 2, every step taken, and with
the allocation counter preloaded nothing allocated inside the loop, which the count's positive control shows it would
see.
"""

from __future__ import annotations

import json
import os
import subprocess

import pytest

from legged_estimation.inference.gn import allocation_counter, driver_program

pytestmark = pytest.mark.gn
RUNS = {("hartley", 4), ("bloesch", 4), ("hartley", 2), ("bloesch", 2)}


def _run(*args: str, preload: bool = True) -> list[dict]:
    env = dict(os.environ)
    env.pop("LD_PRELOAD", None)
    if preload:
        env["LD_PRELOAD"] = str(allocation_counter())
    done = subprocess.run([str(driver_program()), *args], capture_output=True, text=True, env=env, check=True)
    return [json.loads(line) for line in done.stdout.splitlines()]


def test_nothing_in_the_loop_allocates():
    runs = _run()
    assert {(r["family"], r["contacts"]) for r in runs} == RUNS
    for r in runs:
        assert r["allocations"] == 0, r
        assert r["steps"] == 600 and r["solved"] >= 0.95 * r["steps"], r


def test_the_count_sees_an_allocation_in_the_loop():
    for r in _run("--allocate-in-loop"):
        assert r["allocations"] >= r["steps"], r


def test_without_the_counter_the_driver_says_so():
    runs = _run("--steps", "50", preload=False)
    assert {(r["family"], r["contacts"]) for r in runs} == RUNS and all(r["allocations"] is None for r in runs)


def test_an_argument_it_does_not_know_is_refused():
    done = subprocess.run([str(driver_program()), "--fast"], capture_output=True, text=True)
    assert done.returncode == 2 and "usage" in done.stderr
