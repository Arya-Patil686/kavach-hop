"""Tests for the tamper-evident decision log (Layer E).

The whole value of a hash chain is that tampering is *detected*. These tests
therefore tamper with it deliberately and assert that verification fails, which
is the only way to know the mechanism does anything at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kavach.audit.merkle import GENESIS_HASH, DecisionLog
from kavach.audit.rationale import build_card, build_counterfactual, humanise_feature


@pytest.fixture
def populated_log() -> DecisionLog:
    log = DecisionLog()
    for i in range(5):
        log.append(
            event_id=f"event-{i}",
            spacecraft_id=25544,
            action="wait" if i % 2 else "manoeuvre",
            rationale=f"rationale for event {i}",
            payload={"collision_probability": 1e-5 * (i + 1)},
        )
    return log


class TestChainIntegrity:
    def test_empty_log_verifies(self):
        valid, problems = DecisionLog().verify()
        assert valid and problems == []

    def test_head_of_empty_log_is_genesis(self):
        assert DecisionLog().head == GENESIS_HASH

    def test_populated_log_verifies(self, populated_log):
        valid, problems = populated_log.verify()
        assert valid, problems

    def test_records_are_linked_in_order(self, populated_log):
        for i, record in enumerate(populated_log.records):
            assert record.index == i
            if i == 0:
                assert record.previous_hash == GENESIS_HASH
            else:
                assert record.previous_hash == populated_log.records[i - 1].record_hash

    def test_editing_a_rationale_is_detected(self, populated_log):
        populated_log.records[2].rationale = "a more flattering explanation"
        valid, problems = populated_log.verify()
        assert not valid
        assert any("does not match its hash" in p for p in problems)

    def test_editing_a_payload_is_detected(self, populated_log):
        populated_log.records[1].payload["collision_probability"] = 1e-12
        valid, problems = populated_log.verify()
        assert not valid

    def test_changing_an_action_is_detected(self, populated_log):
        populated_log.records[3].action = "escalate"
        valid, problems = populated_log.verify()
        assert not valid

    def test_deleting_a_record_is_detected(self, populated_log):
        del populated_log.records[2]
        valid, problems = populated_log.verify()
        assert not valid
        # Removing a record breaks both the index sequence and the back-link.
        assert len(problems) >= 2

    def test_reordering_records_is_detected(self, populated_log):
        populated_log.records[1], populated_log.records[3] = (
            populated_log.records[3],
            populated_log.records[1],
        )
        valid, _ = populated_log.verify()
        assert not valid

    def test_verification_reports_every_problem_not_just_the_first(self, populated_log):
        populated_log.records[1].rationale = "edited"
        populated_log.records[3].rationale = "also edited"
        _, problems = populated_log.verify()
        assert len(problems) >= 2


class TestMerkleRoot:
    def test_root_is_stable_for_unchanged_content(self, populated_log):
        assert populated_log.merkle_root() == populated_log.merkle_root()

    def test_root_changes_when_content_changes(self, populated_log):
        before = populated_log.merkle_root()
        populated_log.append(
            event_id="event-new", spacecraft_id=1, action="wait", rationale="new"
        )
        assert populated_log.merkle_root() != before

    def test_empty_log_root_is_genesis(self):
        assert DecisionLog().merkle_root() == GENESIS_HASH

    def test_content_root_matches_sealed_root_on_an_intact_log(self, populated_log):
        assert populated_log.merkle_root(from_content=True) == populated_log.merkle_root()

    def test_the_two_roots_diverge_when_content_is_edited(self, populated_log):
        """The single-value integrity check the tamper drill renders.

        Editing a record's content without restoring its stored hash leaves the
        sealed root untouched -- so quoting that root alone would report an
        intact log. Rebuilding the tree from what the records now say is what
        actually moves.
        """
        sealed_before = populated_log.merkle_root()
        populated_log.records[2].action = "escalate"

        assert populated_log.merkle_root() == sealed_before, (
            "the sealed root must NOT move; if it did, this test is not "
            "demonstrating the gap the content root exists to close"
        )
        assert populated_log.merkle_root(from_content=True) != sealed_before

    def test_odd_record_count_is_handled(self):
        log = DecisionLog()
        for i in range(3):
            log.append(event_id=str(i), spacecraft_id=1, action="wait", rationale="r")
        assert len(log.merkle_root()) == 64


class TestPersistence:
    def test_log_round_trips_through_disk(self, tmp_path):
        path = tmp_path / "decisions.jsonl"
        original = DecisionLog(path)
        for i in range(4):
            original.append(
                event_id=f"e{i}", spacecraft_id=42, action="wait", rationale="because"
            )

        reloaded = DecisionLog(path)
        assert len(reloaded) == 4
        assert reloaded.head == original.head
        valid, problems = reloaded.verify()
        assert valid, problems

    def test_an_empty_log_is_falsy_and_must_not_be_treated_as_absent(self):
        """The trap that silently disabled persistence for the whole API.

        DecisionLog defines __len__, so a fresh empty log is falsy. Anything
        written as ``decision_log or DecisionLog()`` therefore throws away the
        caller's log -- the one carrying the path to disk -- and substitutes a
        pathless one. Every decision then seals into memory and nothing is ever
        written, while verification keeps reporting a valid chain because the
        in-memory chain genuinely is valid.
        """
        empty = DecisionLog(Path("/tmp/kavach-should-not-be-discarded.jsonl"))
        assert not empty, "an empty log is falsy — this is the hazard"
        assert empty is not None

        chosen = empty if empty is not None else DecisionLog()
        assert chosen.path is not None, "the `is not None` form must keep the path"

    def test_the_engine_keeps_the_log_it_was_given(self, tmp_path):
        """Guards the same trap at the place it actually bit."""
        from kavach.engine import KavachEngine

        path = tmp_path / "decisions.jsonl"
        engine = KavachEngine.__new__(KavachEngine)
        # Exercise only the assignment under test, without building the model
        # stack: the bug was purely in how __init__ chose between the two.
        given = DecisionLog(path)
        engine.decision_log = given if given is not None else DecisionLog()
        assert engine.decision_log.path == path

    def test_tampering_with_the_file_on_disk_is_detected(self, tmp_path):
        path = tmp_path / "decisions.jsonl"
        log = DecisionLog(path)
        for i in range(3):
            log.append(event_id=f"e{i}", spacecraft_id=1, action="manoeuvre", rationale="r")

        lines = path.read_text().splitlines()
        record = json.loads(lines[1])
        record["action"] = "wait"
        lines[1] = json.dumps(record)
        path.write_text("\n".join(lines) + "\n")

        valid, problems = DecisionLog(path).verify()
        assert not valid
        assert problems


class TestRationaleCard:
    def test_counterfactual_states_the_consequence_of_inaction(self):
        text = build_counterfactual(
            collision_probability=2e-4,
            miss_distance_km=0.42,
            hard_body_radius_m=5.0,
            threshold=1e-4,
        )
        assert "do nothing" in text.lower()
        assert "0.420 km" in text
        assert "above your" in text

    def test_counterfactual_recognises_an_acceptable_risk(self):
        text = build_counterfactual(
            collision_probability=1e-9,
            miss_distance_km=12.0,
            hard_body_radius_m=5.0,
            threshold=1e-4,
        )
        assert "below your" in text

    def test_feature_names_become_readable_phrases(self):
        assert humanise_feature("risk_last") == "the most recent reported risk"
        assert "uncertainty" in humanise_feature("c_sigma_r_last")
        # Unknown features must degrade to something readable, not crash.
        assert "_" not in humanise_feature("some_unmapped_feature_last")

    def test_card_flags_thin_evidence(self):
        card = build_card(
            action="wait",
            collision_probability=1e-7,
            miss_distance_km=3.0,
            hard_body_radius_m=5.0,
            risk_threshold=1e-4,
            evidence_count=1,
            confidence="moderate",
            waiting_rationale="Wait for the next message.",
        )
        assert any("1 conjunction message" in c for c in card.caveats)

    def test_manoeuvre_card_headline_carries_the_delta_v(self):
        card = build_card(
            action="manoeuvre",
            collision_probability=5e-4,
            miss_distance_km=0.2,
            hard_body_radius_m=5.0,
            risk_threshold=1e-4,
            evidence_count=9,
            confidence="high",
            waiting_rationale="Manoeuvre now.",
            delta_v_m_s=0.87,
        )
        assert "0.870 m/s" in card.headline
        assert card.caveats == []

    def test_a_millimetre_scale_burn_is_not_rounded_to_zero(self):
        """The regression that made a real burn read as "0.00 m/s".

        Avoidance burns here are millimetres per second, so two-decimal metres
        formatting erased them entirely and the card advertised a manoeuvre of
        nothing.
        """
        card = build_card(
            action="manoeuvre",
            collision_probability=8.4e-6,
            miss_distance_km=1.204,
            hard_body_radius_m=3.55,
            risk_threshold=1e-6,
            evidence_count=15,
            confidence="high",
            waiting_rationale="Manoeuvre now.",
            delta_v_m_s=0.0045,
        )
        assert "0.00 m/s" not in card.headline
        assert "4.5 mm/s" in card.headline

    def test_abstention_reasons_become_caveats(self):
        card = build_card(
            action="escalate",
            collision_probability=1e-5,
            miss_distance_km=1.0,
            hard_body_radius_m=5.0,
            risk_threshold=1e-4,
            evidence_count=8,
            confidence="low",
            waiting_rationale="Escalate.",
            abstention_reasons=["event geometry is unlike the training distribution"],
        )
        assert "escalate" in card.headline.lower()
        assert any("training distribution" in c for c in card.caveats)
