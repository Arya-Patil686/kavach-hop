import narrative from '../generated/demoNarrative.json'

/**
 * The demonstration's guidance, measured rather than written.
 *
 * The "what to try" panel tells a judge to scrub to a specific message and drag
 * the budget to a specific value. Those are claims about what the engine does,
 * and typing them into JSX froze them at the moment they were observed — the
 * panel said 15 m/s long after the cost calibration had moved the flip to 25.
 * Pointing someone at a control and having nothing happen is worse than saying
 * nothing at all, and it is exactly the kind of rot nobody notices until a
 * judge is sitting in front of it.
 *
 * So the numbers come from artifacts/demo_narrative.json, which
 * scripts/derive_demo_narrative.py writes by running the real engine over the
 * real event. `make all` regenerates it and `make verify` fails if it drifts
 * from the shipped artefacts, so a retrain that moves the flip breaks the build
 * instead of quietly making this text wrong.
 */

export const DEMO_EVENT = narrative.demo_event_id
export const QUIET_EVENT = narrative.quiet_event_id
export const TAU_FRONTIER = narrative.tau_frontier

const { flip, budget_contrast: budget, profile } = narrative

/** 1-based message numbers, as the scrubber labels them. */
export const FLIP = {
  before: flip.before_message,
  at: flip.message,
  from: flip.from,
  to: flip.to,
  timeBefore: flip.time_to_tca_before,
  timeAt: flip.time_to_tca,
  riskBefore: flip.reported_risk_before,
  riskAfter: flip.reported_risk_after,
  jumpOrders: flip.risk_jump_orders,
}

export const BUDGET_CONTRAST = {
  /** The largest swept budget that does NOT produce a burn. */
  contrast: budget.contrast_budget_m_s,
  /** What it does instead — escalate or wait; the copy says which. */
  recommendation: budget.contrast_recommendation,
  /** The lowest swept budget that does. */
  manoeuvresAt: budget.manoeuvres_at_or_above_m_s,
  /** What the panel opens on. */
  shipped: profile.delta_v_budget_m_s,
}

export const DEMO_PROFILE_THRESHOLD = profile.risk_threshold

/** "1e-11.21" reads badly; the panel wants "1e-11". */
export function formatLogRisk(log10) {
  return `1e${Math.round(log10)}`
}

/** Orders of magnitude, spelled the way the copy reads it. */
export function ordersOfMagnitude(n) {
  const rounded = Math.round(Math.abs(n))
  const words = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven',
    'eight', 'nine', 'ten']
  return words[rounded] ?? String(rounded)
}
