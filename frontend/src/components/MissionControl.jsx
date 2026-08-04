import { AnimatePresence, motion } from 'framer-motion'
import { DEFAULT_PROFILE, DEFAULT_TAU, TAU_FRONTIER } from '../lib/api'
import Reveal from './Reveal'

/**
 * The registration panel from Section 5: catalogue number plus the four
 * mission parameters an operator can actually answer, and the chance-constraint
 * level the decision layer is tuned on.
 *
 * Every control here re-runs the real engine. Nothing is cosmetic, and nothing
 * is mocked — moving the delta-v budget changes the propellant shadow price,
 * which changes the expected cost of burning, which flips the recommendation.
 * That is novelty N3 exposed as a slider rather than asserted on a slide.
 */

const THRESHOLDS = [
  { value: 1e-7, label: '1e-7' },
  { value: 1e-6, label: '1e-6' },
  { value: 1e-5, label: '1e-5' },
  { value: 1e-4, label: '1e-4' },
]

const TUNED_THRESHOLD = 1e-6

export default function MissionControl({
  profile,
  tau,
  onProfileChange,
  onTauChange,
  onReset,
  busy,
  budgetSpent = 0,
  className = '',
}) {
  const set = (key) => (value) => onProfileChange({ ...profile, [key]: value })
  const thresholdMismatch = profile.risk_threshold !== TUNED_THRESHOLD
  const remaining = Math.max(profile.delta_v_budget_m_s - budgetSpent, 0)
  const nearestMeasured = TAU_FRONTIER.reduce(
    (best, row) =>
      Math.abs(row.tau - tau) < Math.abs(best - tau) ? row.tau : best,
    TAU_FRONTIER[0].tau,
  )

  return (
    <Reveal y={18} className={`card overflow-hidden ${className}`}>
      <div className="border-b border-ink/[0.07] px-6 py-4">
        <p className="label">mission control</p>
        <h3 className="mt-1 font-display text-2xl">Register your spacecraft</h3>
        <p className="mt-1.5 text-xs leading-relaxed text-ink/55">
          Four parameters, which is deliberately the minimum a university cubesat
          team can answer. Every one of them re-runs the decision engine.
        </p>
      </div>

      <div className="space-y-6 px-6 py-6">
        <Field
          label="catalogue number"
          hint="NORAD ID of the spacecraft you operate"
        >
          <input
            type="number"
            value={profile.norad_id}
            onChange={(e) => set('norad_id')(Number(e.target.value) || 0)}
            className="w-full rounded-xl border border-ink/15 bg-cream px-3 py-2 font-mono text-sm outline-none transition focus:border-ink/40"
          />
        </Field>

        <Slider
          label="hard-body radius"
          value={profile.hard_body_radius_m}
          min={0.5}
          max={20}
          step={0.05}
          unit="m"
          hint="Combined radius of the two objects. Enters the probability integral as its square."
          onChange={set('hard_body_radius_m')}
        />

        <Slider
          label="delta-v budget remaining"
          value={profile.delta_v_budget_m_s}
          min={2}
          max={150}
          step={1}
          unit="m/s"
          hint="Priced as a depleting lifetime resource, not a per-event expense. Drag it down and watch the engine stop being willing to burn."
          onChange={set('delta_v_budget_m_s')}
          emphasis
        />

        {budgetSpent > 0 && (
          <div className="rounded-xl border border-ember/20 bg-ember/[0.05] px-4 py-3">
            <div className="flex items-baseline justify-between">
              <span className="label">spent on manoeuvres this session</span>
              <span className="font-mono text-sm text-ember">
                {budgetSpent.toFixed(4)} m/s
              </span>
            </div>
            <div className="mt-1 flex items-baseline justify-between">
              <span className="label">remaining</span>
              <span className="font-mono text-sm">{remaining.toFixed(3)} m/s</span>
            </div>
          </div>
        )}

        <Field label="propulsion" hint="Electric needs far longer to commit, which moves the decision deadline earlier.">
          <div className="flex gap-2">
            {['chemical', 'electric'].map((kind) => (
              <button
                key={kind}
                type="button"
                onClick={() => set('propulsion_type')(kind)}
                className={
                  profile.propulsion_type === kind ? 'pill-dark flex-1 justify-center' : 'pill-ghost flex-1 justify-center'
                }
              >
                {kind}
              </button>
            ))}
          </div>
        </Field>

        <Field
          label="acceptable risk threshold"
          hint="Your declared indifference point. The cost model is derived from it, so it sets where the engine breaks even."
        >
          <div className="flex gap-2">
            {THRESHOLDS.map((option) => (
              <button
                key={option.label}
                type="button"
                onClick={() => set('risk_threshold')(option.value)}
                className={
                  profile.risk_threshold === option.value
                    ? 'pill-dark flex-1 justify-center !px-2'
                    : 'pill-ghost flex-1 justify-center !px-2'
                }
              >
                <span className="font-mono text-xs">{option.label}</span>
              </button>
            ))}
          </div>
        </Field>

        {/* The coupling warning. This is the honest bit: tau constrains
            P(risk >= threshold), so moving the threshold silently changes what
            the tuned tau means. */}
        <AnimatePresence>
          {thresholdMismatch && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              exit={{ opacity: 0, height: 0 }}
              className="overflow-hidden rounded-xl border border-ember/30 bg-ember/[0.06] px-4 py-3"
            >
              <p className="label text-ember">τ is no longer the tuned value</p>
              <p className="mt-1.5 text-xs leading-relaxed text-ink/70">
                The chance constraint is on{' '}
                <span className="font-mono">P(final risk ≥ threshold)</span>, and τ = 0.04
                was selected and validated at a threshold of{' '}
                <span className="font-mono">1e-6</span>. At{' '}
                <span className="font-mono">
                  {THRESHOLDS.find((t) => t.value === profile.risk_threshold)?.label}
                </span>{' '}
                it constrains a different event, so the zero-missed guarantee measured
                over the corpus does not carry across. The engine will still answer;
                the frontier below no longer describes it.
              </p>
            </motion.div>
          )}
        </AnimatePresence>

        <Slider
          label="chance-constraint τ"
          value={tau}
          min={0.005}
          max={0.5}
          step={0.005}
          unit=""
          decimals={3}
          hint="Refuse to accept the risk once P(final risk ≥ threshold) reaches this."
          onChange={onTauChange}
          emphasis
        />

        <div className="rounded-xl border border-ink/10 bg-cream/60 px-4 py-3">
          <p className="label">
            measured frontier at a {TUNED_THRESHOLD.toExponential(0)} threshold
          </p>
          <table className="mt-2 w-full font-mono text-[11px]">
            <thead>
              <tr className="text-ink/40">
                <th className="text-left font-normal">τ</th>
                <th className="text-right font-normal">missed</th>
                <th className="text-right font-normal">burns↓</th>
                <th className="text-right font-normal">Δv↓</th>
                <th className="text-right font-normal">escal.</th>
              </tr>
            </thead>
            <tbody>
              {TAU_FRONTIER.map((row) => {
                // Nearest measured row, not a fixed window: the frontier is
                // unevenly spaced, so a window wide enough for the sparse end
                // lights two rows at once down at the dense end.
                const active = row.tau === nearestMeasured
                return (
                  <tr
                    key={row.tau}
                    className={active ? 'text-ink' : 'text-ink/45'}
                  >
                    <td className={active ? 'font-semibold' : ''}>
                      {active && <span className="mr-1 text-ember">▸</span>}
                      {row.tau}
                    </td>
                    <td className="text-right">{row.missed}</td>
                    <td className="text-right">{row.burns}%</td>
                    <td className="text-right">{row.deltaV}%</td>
                    <td className="text-right">{row.escalation}%</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          <p className="mt-2 text-[10px] leading-relaxed text-ink/45">
            Zero missed events is a hard constraint in the specification, so{' '}
            {DEFAULT_TAU} ships — the loosest level that still misses none.
            Loosening it further buys back analyst load — that trade is yours,
            and it is the reason this is a control rather than a constant.
          </p>
        </div>

        <div className="flex items-center gap-2 border-t border-ink/10 pt-4">
          <button type="button" onClick={onReset} className="pill-ghost">
            Reset to defaults
          </button>
          {busy && <span className="label">re-running engine…</span>}
        </div>
      </div>
    </Reveal>
  )
}

function Field({ label, hint, children }) {
  return (
    <div>
      <p className="label">{label}</p>
      {children && <div className="mt-2">{children}</div>}
      {hint && <p className="mt-1.5 text-[11px] leading-relaxed text-ink/45">{hint}</p>}
    </div>
  )
}

function Slider({ label, value, min, max, step, unit, hint, onChange, decimals = 2, emphasis }) {
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <p className="label">{label}</p>
        <span className={`font-mono text-sm ${emphasis ? 'text-ink' : 'text-ink/70'}`}>
          {Number(value).toFixed(decimals)} {unit}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="mt-2 w-full accent-ink"
      />
      {hint && <p className="mt-1.5 text-[11px] leading-relaxed text-ink/45">{hint}</p>}
    </div>
  )
}

export { DEFAULT_PROFILE, DEFAULT_TAU }
