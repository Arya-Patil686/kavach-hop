import { motion } from 'framer-motion'
import Reveal from './Reveal'
import { formatDeltaV, formatHours, oddsText } from '../lib/api'

const ACTION_STYLES = {
  wait: {
    accent: 'bg-moss',
    accentHex: '#5A6B4B',
    text: 'text-moss',
    ring: 'ring-moss/25',
    tint: 'bg-moss/[0.06]',
    verb: 'Wait',
  },
  manoeuvre: {
    accent: 'bg-ember',
    accentHex: '#C4462F',
    text: 'text-ember',
    ring: 'ring-ember/25',
    tint: 'bg-ember/[0.06]',
    verb: 'Manoeuvre',
  },
  escalate: {
    accent: 'bg-clay',
    accentHex: '#C8B49A',
    text: 'text-ink/70',
    ring: 'ring-clay/40',
    tint: 'bg-clay/[0.12]',
    verb: 'Escalate',
  },
}

/**
 * The decision card: the primary object in the interface.
 *
 * A probability alone has never told anyone when to fire a thruster, so what
 * leads here is the recommendation, its cost, its deadline and its reasoning.
 * The raw probability is present but subordinate.
 */
export default function DecisionCard({
  assessment,
  onApplyManoeuvre,
  manoeuvred,
  unavailable = false,
  className = '',
}) {
  if (!assessment) return <CardSkeleton className={className} unavailable={unavailable} />

  const decision = assessment.decision ?? {}
  const card = assessment.card ?? {}
  const manoeuvre = assessment.manoeuvre
  const abstention = assessment.abstention ?? {}
  const action = decision.recommendation ?? 'wait'
  const style = ACTION_STYLES[action] ?? ACTION_STYLES.wait

  return (
    <Reveal y={20} className={`card overflow-hidden ${className}`}>
      {/* Accent rail */}
      {/* The verdict rail tweens between colours rather than cutting. A hard
          swap from green to red reads as a glitch; a half-second cross-fade
          reads as the system changing its mind, which is what happened. */}
      <motion.div
        layout
        className="h-1 w-full"
        initial={false}
        animate={{ backgroundColor: style.accentHex }}
        transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
      />

      <div className={`p-6 md:p-7 ${style.tint}`}>
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="label">recommendation</p>
            {/* Keyed on the headline text, and deliberately NOT wrapped in
                AnimatePresence with mode="wait". That wrapper holds the
                incoming element back until the outgoing one finishes exiting,
                and under rapid re-assessment — which is exactly what the
                sliders produce — the exit never completes and the headline
                sticks on a recommendation the rest of the card has already
                moved past. A keyed remount animates in without that deadlock. */}
            <motion.h3
              key={card.headline ?? action}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.3 }}
              className="mt-1 font-display text-3xl leading-tight md:text-4xl"
            >
              {card.headline ?? style.verb}
            </motion.h3>
          </div>
          <ConfidenceBadge confidence={abstention.confidence} abstain={abstention.abstain} />
        </div>

        {/* The four numbers an operator reads first */}
        <div className="mt-6 grid grid-cols-2 gap-x-6 gap-y-5 sm:grid-cols-4">
          <Metric
            label="collision probability"
            value={
              assessment.collision_probability
                ? assessment.collision_probability.toExponential(2)
                : '—'
            }
            sub={oddsText(assessment.collision_probability)}
          />
          <Metric
            label="decision deadline"
            value={formatHours(decision.hours_until_deadline)}
            sub="until waiting is irrecoverable"
          />
          <Metric
            label="next message"
            value={
              decision.next_cdm_expected_days != null
                ? formatHours(decision.next_cdm_expected_days * 24)
                : '—'
            }
            sub={
              decision.next_cdm_arrives_before_deadline
                ? 'arrives in time to act'
                : 'arrives too late to act'
            }
            warn={!decision.next_cdm_arrives_before_deadline}
          />
          <Metric
            label="cost to act now"
            value={formatDeltaV(decision.delta_v_if_act_now_m_s)}
            sub={
              decision.delta_v_if_act_later_m_s != null &&
              isFinite(decision.delta_v_if_act_later_m_s)
                ? `${formatDeltaV(decision.delta_v_if_act_later_m_s)} if you wait`
                : ''
            }
          />
        </div>

        {/* The value of waiting, stated as a probability an operator can act on */}
        {decision.probability_resolves_itself != null && (
          <div className="mt-6 rounded-2xl border border-ink/10 bg-cream/70 px-5 py-4">
            <div className="flex items-baseline justify-between gap-3">
              <p className="label">chance this resolves on its own</p>
              <p className="font-mono text-sm">
                {(decision.probability_resolves_itself * 100).toFixed(0)}%
              </p>
            </div>
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-ink/10">
              <motion.div
                className="h-full rounded-full bg-moss"
                initial={{ width: 0 }}
                animate={{
                  width: `${Math.min(decision.probability_resolves_itself * 100, 100)}%`,
                }}
                transition={{ duration: 1, ease: [0.22, 1, 0.36, 1], delay: 0.2 }}
              />
            </div>
          </div>
        )}

        {/* Reasoning */}
        <div className="mt-6">
          <p className="label">why</p>
          <p className="mt-2 text-[15px] leading-relaxed text-ink/80">
            {card.rationale ?? decision.rationale}
          </p>
        </div>

        {/* Counterfactual — what happens if you override us */}
        {card.counterfactual && (
          <div className="mt-5 border-l-2 border-ink/15 pl-4">
            <p className="label">if you do nothing</p>
            <p className="mt-1.5 text-sm leading-relaxed text-ink/65">{card.counterfactual}</p>
          </div>
        )}

        {card.caveats?.length > 0 && (
          <ul className="mt-5 space-y-1.5">
            {card.caveats.map((caveat, i) => (
              <li key={i} className="flex gap-2 text-xs leading-relaxed text-ink/55">
                <span className="mt-[6px] inline-block h-1 w-1 shrink-0 rounded-full bg-clay" />
                {caveat}
              </li>
            ))}
          </ul>
        )}

        {/* The burn, when there is one */}
        {manoeuvre?.feasible && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            transition={{ duration: 0.5 }}
            className="mt-6 overflow-hidden rounded-2xl border border-ember/20 bg-ember/[0.04] p-5"
          >
            <p className="label">executable burn</p>
            <div className="mt-3 grid grid-cols-2 gap-4 sm:grid-cols-4">
              <Metric label="delta-v" value={formatDeltaV(manoeuvre.delta_v_m_s)} />
              <Metric label="direction" value="along-track" />
              <Metric
                label="lead time"
                value={`${manoeuvre.lead_time_hours.toFixed(1)} h`}
                sub="before closest approach"
              />
              <Metric
                label="residual risk"
                value={manoeuvre.probability_after.toExponential(1)}
                sub={`from ${manoeuvre.probability_before.toExponential(1)}`}
              />
            </div>
            <p className="mt-4 text-xs leading-relaxed text-ink/60">
              Miss distance opens from {manoeuvre.miss_distance_before_km.toFixed(3)} km to{' '}
              {manoeuvre.miss_distance_after_km.toFixed(3)} km. Semi-major axis changes by{' '}
              {manoeuvre.semi_major_axis_change_m.toFixed(1)} m. This residual probability was
              recomputed from the re-propagated trajectory, not predicted.
            </p>
            {onApplyManoeuvre && (
              <button
                type="button"
                onClick={onApplyManoeuvre}
                className={`mt-4 ${manoeuvred ? 'pill-ghost' : 'pill-dark'}`}
              >
                {manoeuvred ? 'Manoeuvre applied — reset' : 'Apply manoeuvre'}
                <span aria-hidden>{manoeuvred ? '↺' : '→'}</span>
              </button>
            )}
          </motion.div>
        )}

        {/* Audit */}
        {assessment.audit_hash && (
          <div className="mt-6 flex items-center gap-2 border-t border-ink/10 pt-4">
            <span className="label">sealed in decision log</span>
            <code className="font-mono text-[10px] text-ink/40">
              {assessment.audit_hash.slice(0, 20)}…
            </code>
          </div>
        )}
      </div>
    </Reveal>
  )
}

function ConfidenceBadge({ confidence, abstain }) {
  const tone =
    abstain || confidence === 'low'
      ? 'border-ember/30 text-ember'
      : confidence === 'moderate'
        ? 'border-clay text-ink/60'
        : 'border-moss/30 text-moss'
  return (
    <span
      className={`shrink-0 rounded-full border px-3 py-1 font-mono text-[10px] uppercase tracking-widest ${tone}`}
    >
      {abstain ? 'abstained' : `${confidence ?? 'high'} confidence`}
    </span>
  )
}

function Metric({ label, value, sub, warn }) {
  return (
    <div>
      <p className="label">{label}</p>
      <p className="mt-1 font-mono text-lg leading-none">{value}</p>
      {sub && (
        <p className={`mt-1.5 text-[11px] leading-tight ${warn ? 'text-ember' : 'text-ink/45'}`}>
          {sub}
        </p>
      )}
    </div>
  )
}

function CardSkeleton({ className, unavailable }) {
  return (
    <div className={`card flex min-h-[320px] items-center justify-center ${className}`}>
      <span className="label max-w-xs text-center leading-relaxed">
        {unavailable
          ? 'no decision — the engine runs server-side and this deployment has no backend'
          : 'awaiting assessment'}
      </span>
    </div>
  )
}
