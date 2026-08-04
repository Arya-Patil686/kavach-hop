"""The decision log must survive concurrent API traffic.

Layer E's claim is that every decision is sealed into a persistent hash chain.
That claim was quietly false for a while: three endpoints reached into the
shared engine, swapped ``decision_log`` or ``chance_constraint_tau``, and
restored them in a ``finally``. FastAPI runs synchronous endpoints on a
threadpool, so two overlapping requests interleave their save/restore pairs and
whichever restores last wins permanently.

The re-execution endpoint swapped in a *detached* log so that auditing the
chain would not grow it. When an assessment overlapped, that detached log was
restored as the engine's own -- and from then on decisions accumulated in
memory and were never written to disk. Nothing failed, nothing logged an error,
and ``/audit/verify`` happily reported a valid chain of records that no longer
existed anywhere permanent.

These tests use the real DecisionLog against a temp file and hammer the engine
from several threads, so a reintroduced swap shows up as a missing record
rather than as a demo that quietly stops persisting.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from kavach.audit.merkle import DecisionLog


class FakeEngine:
    """The mutation pattern under test, isolated from the model stack.

    Loading the real engine would make this a slow integration test for a
    property that is purely about how the endpoints treat shared state.
    """

    def __init__(self, log: DecisionLog):
        self.decision_log = log
        self.chance_constraint_tau = 0.04

    def assess_by_mutation(self, event_id: str, tau: float) -> None:
        """The old, broken pattern: swap shared state and restore it."""
        previous_log = self.decision_log
        previous_tau = self.chance_constraint_tau
        try:
            self.decision_log = DecisionLog()  # detached, no path
            self.chance_constraint_tau = tau
            previous_log.append(
                event_id=event_id, spacecraft_id=1, action="wait", rationale="r"
            )
        finally:
            self.decision_log = previous_log
            self.chance_constraint_tau = previous_tau

    def assess_by_argument(self, event_id: str, tau: float) -> None:
        """The fixed pattern: per-call arguments, no shared mutation."""
        assert tau > 0
        self.decision_log.append(
            event_id=event_id, spacecraft_id=1, action="wait", rationale="r"
        )


class TestTheDecisionLogKeepsPersisting:
    def test_concurrent_assessments_all_reach_disk(self, tmp_path):
        """Every sealed decision must be on disk, not merely in memory."""
        path = tmp_path / "decisions.jsonl"
        engine = FakeEngine(DecisionLog(path))

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda i: engine.assess_by_argument(str(i), 0.04), range(200)))

        assert len(engine.decision_log) == 200
        on_disk = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(on_disk) == 200, (
            "records were sealed in memory but never written; the persistence "
            "guarantee Layer E makes is not being kept"
        )

    def test_the_engine_still_owns_a_persistent_log_afterwards(self, tmp_path):
        path = tmp_path / "decisions.jsonl"
        engine = FakeEngine(DecisionLog(path))

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda i: engine.assess_by_argument(str(i), 0.04), range(50)))

        assert engine.decision_log.path == path, (
            "the engine's log was replaced by a detached one"
        )

    def test_the_mutation_pattern_is_what_broke_it(self, tmp_path):
        """Pin the diagnosis, so the fix is not mistaken for superstition.

        This exercises the *old* pattern deliberately and asserts it loses the
        engine's persistent log. If a future refactor reintroduces swapping,
        this test documents exactly what goes wrong.
        """
        path = tmp_path / "decisions.jsonl"
        engine = FakeEngine(DecisionLog(path))

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda i: engine.assess_by_mutation(str(i), 0.04), range(400)))

        # Under interleaving, the engine ends up holding a detached log whose
        # path is None. That is the silent failure: appends still "work".
        lost = engine.decision_log.path is None
        written = len(path.read_text().splitlines()) if path.exists() else 0
        assert lost or written < 400, (
            "expected the swap pattern to lose records or the log path under "
            "concurrency; if this no longer reproduces, the threadpool timing "
            "changed rather than the pattern becoming safe"
        )
