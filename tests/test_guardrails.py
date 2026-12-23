import dataclasses

import pytest

from text2sql.guardrails import (
    MachineState,
    UnsafeError,
    Watchdog,
    load_safety,
    problems,
    wait_until_safe,
)

LIMITS = load_safety()
GOOD = MachineState(8, 12, 7.9, 9, 30)


@pytest.mark.parametrize("field", [f.name for f in dataclasses.fields(MachineState)])
def test_each_shortage_blocks_the_start(field):
    assert problems(GOOD, LIMITS, starting=True) == []
    assert len(problems(dataclasses.replace(GOOD, **{field: 0.5}), LIMITS, starting=True)) == 1


def test_own_vram_use_is_not_a_problem_while_running():
    assert problems(dataclasses.replace(GOOD, vram_free_gb=0.2), LIMITS, starting=False) == []


def test_wait_gives_up_instead_of_running_on_a_busy_machine():
    waits = []
    busy = dataclasses.replace(GOOD, vram_free_gb=2)
    with pytest.raises(UnsafeError, match="VRAM"):
        wait_until_safe(LIMITS, lambda _: None, lambda: busy, waits.append)
    assert sum(waits) == LIMITS.wait_minutes * 60


def test_wait_continues_when_the_machine_frees_up():
    states = iter([dataclasses.replace(GOOD, ram_free_gb=1), GOOD])
    wait_until_safe(LIMITS, lambda _: None, lambda: next(states), lambda _: None)


def test_watchdog_needs_repeated_shortage():
    low = dataclasses.replace(GOOD, ram_free_gb=0.5)
    states = iter([low, low, GOOD, low, low, low])
    dog = Watchdog(LIMITS, lambda: next(states))
    gap = LIMITS.check_seconds + 1
    results = [dog.check(gap * i) for i in range(1, 7)]
    assert results[:5] == [None] * 5 and "RAM" in results[5]
    assert dog.check(gap * 6 + 1) is None  # Chưa tới lượt đo
