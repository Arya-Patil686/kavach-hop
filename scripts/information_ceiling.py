#!/usr/bin/env python
"""How many wasted burns could *any* policy avoid, given the two-day blackout?

This bounds the whole project's value proposition, independently of our model.

A fixed-threshold rule burns the moment a message reports risk above the
operator's threshold. Most of those events then decay to nothing, so most of
those burns are wasted. The question is how many of them were *knowably*
wasted using only the information an operator actually has -- that is, before
the two-day blackout where ESA publishes no further messages.

Split the wasted burns two ways:

**Observable waste.** Risk had already fallen back below the threshold by the
last admissible message. A policy that waits and looks can see this and skip
the burn. This is the headroom our value-of-waiting engine is competing for.

**Unobservable waste.** Risk was still above the threshold at the last message
and only decayed inside the blackout. No policy operating on admissible data
can avoid these, ours included. This is the floor.

The ratio matters because it decides whether a disappointing result is a
tuning failure or a fact about the data, and those need very different
responses.

    python scripts/information_ceiling.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from kavach.data.kelvins import FORECAST_HORIZON_DAYS, build_events, load_raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--threshold", type=float, default=-6.0)
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "information_ceiling.json"))
    args = parser.parse_args()

    threshold = args.threshold
    raw = load_raw(args.data_dir, "train")
    frame, labels = build_events(raw)
    admissible = frame[frame["time_to_tca"] >= FORECAST_HORIZON_DAYS]

    # Events a threshold rule ever fires on: risk crossed the line at least once
    # among the messages an operator is allowed to act on.
    peak = admissible.groupby("event_id")["risk"].max()
    fires = peak[peak >= threshold].index
    final = labels.loc[fires]

    last_index = admissible.groupby("event_id")["time_to_tca"].idxmin()
    last_risk = admissible.loc[last_index].set_index("event_id")["risk"]

    wasted = final[final < threshold].index
    last_on_wasted = last_risk.loc[wasted]
    observable = int((last_on_wasted < threshold).sum())
    unobservable = int((last_on_wasted >= threshold).sum())

    ceiling_pct = 100.0 * observable / len(fires)

    print("=" * 78)
    print(f"INFORMATION CEILING at a {10**threshold:.0e} action threshold")
    print("=" * 78)
    print(f"  events a threshold rule fires on        {len(fires):>7,}")
    print(f"    genuinely high risk                   {int((final >= threshold).sum()):>7,}")
    print(
        f"    harmless, i.e. a wasted burn          {len(wasted):>7,}  "
        f"({100 * len(wasted) / len(fires):.1f}%)"
    )
    print()
    print("  OF THE WASTED BURNS:")
    print(
        f"    already decayed by the last message   {observable:>7,}  "
        f"({100 * observable / len(wasted):.1f}%)   <- avoidable by waiting"
    )
    print(
        f"    only decayed inside the blackout      {unobservable:>7,}  "
        f"({100 * unobservable / len(wasted):.1f}%)   <- avoidable by nobody"
    )
    print()
    print(f"  CEILING: the best conceivable waiting policy avoids {ceiling_pct:.1f}% of all burns.")

    # -- the safety ceiling ------------------------------------------------
    # The waste ceiling bounds how much propellant any waiting policy could
    # save. This bounds the other axis: how many dangerous events any policy
    # deciding on the last admissible message could possibly catch.
    #
    # Two ways an event escapes such a decider. Its risk may never cross the
    # threshold among the messages an operator is allowed to act on, so there
    # is nothing to react to. Or it may cross and then fall back below by the
    # last message -- a spike-then-dip -- so a decider reading only that last
    # message sees a quiet event. Neither is a modelling failure; the
    # information required is not in the admissible data.
    danger = labels[labels >= threshold].index
    with_messages = [e for e in danger if e in peak.index]
    never_crosses = [e for e in with_messages if peak.loc[e] < threshold]
    spike_then_dip = [
        e for e in with_messages
        if peak.loc[e] >= threshold and last_risk.loc[e] < threshold
    ]
    safety_ceiling = len(never_crosses) + len(spike_then_dip)

    print()
    print(f"  SAFETY CEILING at the same threshold, over {len(danger)} dangerous events:")
    print(
        f"    never cross the line in admissible data {len(never_crosses):>7,}"
        "   <- nothing to react to"
    )
    print(
        f"    cross, then fall back by the last CDM   {len(spike_then_dip):>7,}"
        "   <- looks quiet at decision time"
    )
    print(
        f"    a last-message decider therefore misses {safety_ceiling:>7,}"
        f"   ({100 * safety_ceiling / len(danger):.1f}% of the dangerous events)"
    )
    print()
    print("  This is the figure to read the replay's zero-missed result against.")
    print("  Escalation is what buys past it: an event the model cannot resolve is")
    print("  handed to a human rather than silently accepted, so the policy is not")
    print("  bound by what a last-message decider could infer on its own.")
    print()
    print("  Read this against the measured burn reduction. A result far below the")
    print("  ceiling is a fixable problem in our policy. A result near it is the data")
    print("  talking, and no amount of tuning will move it.")
    print("=" * 78)

    payload = {
        "threshold_log10": threshold,
        "n_events_fired_on": len(fires),
        "n_truly_high_risk": int((final >= threshold).sum()),
        "n_wasted_burns": len(wasted),
        "n_observable_waste": observable,
        "n_unobservable_waste": unobservable,
        "ceiling_burn_reduction_pct": ceiling_pct,
        # The safety ceiling: how many dangerous events are unreachable by any
        # policy deciding on the last admissible message.
        "n_dangerous_events": len(danger),
        "n_never_crosses_threshold": len(never_crosses),
        "n_spike_then_dip": len(spike_then_dip),
        "safety_ceiling_missed": safety_ceiling,
        "safety_ceiling_missed_pct": 100.0 * safety_ceiling / len(danger),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
