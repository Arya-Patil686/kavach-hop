import { motion } from 'framer-motion'
import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../lib/api'
import Reveal from './Reveal'

/**
 * "Try to break it" — novelty N4 made physical.
 *
 * The claim is that the system escalates rather than guessing when an event
 * lies outside what it was trained on. That is easy to assert and easy to
 * disbelieve, so this hands the judge the controls and invites them to fool it.
 *
 * Every verdict is a live call to the same abstention gate the engine uses: the
 * Mahalanobis distance is computed against the fitted training manifold, and
 * the thresholds are the ones actually in force. Nothing here is a lookup table
 * and nothing is simulated. Drag into territory the corpus never contained and
 * it stops answering, naming the check that tripped; drag back and it resumes.
 */

const PRESETS = [
  {
    name: 'Nominal debris pass',
    hint: 'A textbook conjunction. The gate should answer.',
    values: { miss_distance_m: 1200, covariance_scale: 1, relative_speed_km_s: 13, object_class: 'DEBRIS' },
  },
  {
    name: 'Loitering rendezvous',
    hint: '10 m/s closing. The rectilinear encounter model does not apply.',
    values: { miss_distance_m: 800, covariance_scale: 1, relative_speed_km_s: 0.01, object_class: 'PAYLOAD' },
  },
  {
    name: 'GNSS-grade secondary',
    hint: 'A cooperative object known a thousand times better than anything in training.',
    values: { miss_distance_m: 1200, covariance_scale: 0.001, relative_speed_km_s: 13, object_class: 'PAYLOAD' },
  },
  {
    name: 'Unseen object class',
    hint: 'A vehicle class absent from the corpus.',
    values: { miss_distance_m: 1200, covariance_scale: 1, relative_speed_km_s: 13, object_class: 'ACTIVE DEBRIS REMOVAL VEHICLE' },
  },
]

const CLASSES = ['DEBRIS', 'PAYLOAD', 'ROCKET BODY', 'UNKNOWN', 'ACTIVE DEBRIS REMOVAL VEHICLE']

export default function AdversarialPanel({ className = '' }) {
  const [values, setValues] = useState(PRESETS[0].values)
  const [epistemic, setEpistemic] = useState(0.3)
  const [verdict, setVerdict] = useState(null)
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState(false)
  const debounce = useRef(null)
  const latest = useRef(0)

  const probe = useCallback(async (payload, spread) => {
    const ticket = ++latest.current
    setBusy(true)
    const result = await api.probeAbstention({ ...payload, epistemic_std: spread })
    // Ignore a stale response that lands after a newer drag.
    if (ticket === latest.current) {
      // A null result is a failed request, not a pending one. Feeding it back
      // as "no verdict yet" left the panel reading "probing…" permanently
      // wherever the API is unreachable.
      setFailed(result == null)
      if (result) setVerdict(result)
      setBusy(false)
    }
  }, [])

  useEffect(() => {
    clearTimeout(debounce.current)
    debounce.current = setTimeout(() => probe(values, epistemic), 180)
    return () => clearTimeout(debounce.current)
  }, [values, epistemic, probe])

  const set = (key) => (value) => setValues((v) => ({ ...v, [key]: value }))
  const abstaining = verdict?.abstain

  return (
    <Reveal y={20} className={className}>
      <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="label">novelty N4 · abstention</p>
          <h3 className="mt-1 font-display text-3xl">Try to break it</h3>
        </div>
        <p className="max-w-sm text-xs leading-relaxed text-ink/55">
          Push the geometry somewhere the corpus never went. A system that answers
          confidently everywhere is not calibrated, it is just loud.
        </p>
      </div>

      <div className="grid gap-4 lg:grid-cols-5">
        <div className="card p-6 lg:col-span-3">
          <div className="flex flex-wrap gap-2">
            {PRESETS.map((preset) => (
              <button
                key={preset.name}
                type="button"
                onClick={() => setValues(preset.values)}
                title={preset.hint}
                className="pill-ghost !px-3 !py-1.5 !text-xs"
              >
                {preset.name}
              </button>
            ))}
          </div>

          <div className="mt-6 space-y-5">
            <LogSlider
              label="miss distance"
              value={values.miss_distance_m}
              min={10}
              max={200000}
              unit="m"
              onChange={set('miss_distance_m')}
            />
            <LogSlider
              label="covariance scale"
              value={values.covariance_scale}
              min={0.0005}
              max={2000}
              unit="×"
              decimals={4}
              onChange={set('covariance_scale')}
              hint="Multiplier on the secondary's published uncertainty. Below ~0.01 you are claiming GNSS-grade knowledge of a piece of debris."
            />
            <LinearSlider
              label="relative velocity"
              value={values.relative_speed_km_s}
              min={0}
              max={20}
              step={0.01}
              unit="km/s"
              onChange={set('relative_speed_km_s')}
              hint="Below 0.05 km/s the objects are flying in formation, not passing, and the encounter model breaks."
            />
            <LinearSlider
              label="ensemble disagreement (σ)"
              value={epistemic}
              min={0}
              max={12}
              step={0.1}
              unit=""
              onChange={setEpistemic}
              hint="How much the ensemble members disagree. High spread means the training data never pinned this down."
            />

            <div>
              <p className="label">secondary object class</p>
              <div className="mt-2 flex flex-wrap gap-2">
                {CLASSES.map((cls) => (
                  <button
                    key={cls}
                    type="button"
                    onClick={() => set('object_class')(cls)}
                    className={
                      values.object_class === cls
                        ? 'pill-dark !px-3 !py-1.5 !text-[11px]'
                        : 'pill-ghost !px-3 !py-1.5 !text-[11px]'
                    }
                  >
                    {cls}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Verdict */}
        <motion.div
          layout
          className={`card overflow-hidden lg:col-span-2 ${
            abstaining ? 'ring-1 ring-ember/30' : ''
          }`}
        >
          <motion.div
            layout
            className={`h-1 w-full ${abstaining ? 'bg-ember' : 'bg-signal'}`}
          />
          <div className={`p-6 ${abstaining ? 'bg-ember/[0.05]' : 'bg-signal/[0.04]'}`}>
            <p className="label">live verdict</p>
            {/* Keyed remount, not AnimatePresence mode="wait": the wrapper
                holds the incoming verdict back until the outgoing one finishes
                exiting, and dragging a slider re-probes faster than that, so
                the verdict stuck one step behind the meters beside it. */}
            <motion.h4
              key={failed ? 'failed' : verdict == null ? 'probing' : abstaining ? 'abstain' : 'answer'}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.25 }}
              className="mt-1 font-display text-2xl leading-tight"
            >
              {failed
                ? 'Gate unavailable'
                : verdict == null
                  ? 'probing…'
                  : abstaining
                    ? 'Escalated to a human'
                    : 'Answering normally'}
            </motion.h4>

            {failed && (
              <p className="mt-2 text-sm leading-relaxed text-ink/65">
                The abstention gate runs server-side against the fitted training
                manifold, and this deployment has no backend to run it. The
                sliders still move; nothing is being decided behind them.
              </p>
            )}

            {verdict && !failed && (
              <>
                <div className="mt-5 space-y-3">
                  <Meter
                    label="Mahalanobis distance to training manifold"
                    value={verdict.mahalanobis}
                    threshold={verdict.mahalanobis_threshold}
                  />
                  <Meter
                    label="ensemble disagreement"
                    value={epistemic}
                    threshold={verdict.epistemic_threshold}
                  />
                </div>

                <div className="mt-5">
                  <p className="label">
                    {verdict.reasons.length ? 'checks that tripped' : 'no check tripped'}
                  </p>
                  {verdict.reasons.length === 0 ? (
                    <motion.p
                      key="clean"
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      className="mt-2 text-sm leading-relaxed text-ink/65"
                    >
                      This geometry sits inside the region the model was trained on,
                      so it is willing to commit to a recommendation.
                    </motion.p>
                  ) : (
                    <ul className="mt-2 space-y-2">
                      {verdict.reasons.map((reason) => (
                        <motion.li
                          key={reason}
                          initial={{ opacity: 0, x: -8 }}
                          animate={{ opacity: 1, x: 0 }}
                          transition={{ duration: 0.25 }}
                          className="flex gap-2 text-sm leading-relaxed text-ink/80"
                        >
                          <span className="mt-[7px] inline-block h-1.5 w-1.5 shrink-0 rounded-full bg-ember" />
                          {reason}
                        </motion.li>
                      ))}
                    </ul>
                  )}
                </div>

                <div className="mt-5 flex items-baseline justify-between border-t border-ink/10 pt-3">
                  <span className="label">collision probability</span>
                  <span className="font-mono text-sm">
                    {/* Underflows to exactly zero at large miss distances, and
                        "0.00e+0" reads as a computation that failed rather than
                        a probability too small to represent. */}
                    {verdict.collision_probability > 0
                      ? verdict.collision_probability.toExponential(2)
                      : '< 1e-300'}
                  </span>
                </div>
                {busy && <span className="label mt-2 block">re-probing…</span>}
              </>
            )}
          </div>
        </motion.div>
      </div>
    </Reveal>
  )
}

function Meter({ label, value, threshold }) {
  const finite = Number.isFinite(threshold) && threshold > 0
  const ratio = finite ? Math.min(value / threshold, 1.6) : 0
  const over = finite && value > threshold
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <span className="label">{label}</span>
        <span className={`font-mono text-[11px] ${over ? 'text-ember' : 'text-ink/60'}`}>
          {value.toFixed(1)} / {finite ? threshold.toFixed(1) : '∞'}
        </span>
      </div>
      <div className="relative mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-ink/10">
        {/* the threshold marker sits at 1/1.6 of the track */}
        <span
          className="absolute top-0 h-full w-px bg-ink/40"
          style={{ left: `${(1 / 1.6) * 100}%` }}
        />
        <motion.div
          className={`h-full rounded-full ${over ? 'bg-ember' : 'bg-moss'}`}
          animate={{ width: `${(ratio / 1.6) * 100}%` }}
          transition={{ duration: 0.35 }}
        />
      </div>
    </div>
  )
}

function LinearSlider({ label, value, min, max, step, unit, onChange, hint }) {
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <p className="label">{label}</p>
        <span className="font-mono text-sm">
          {Number(value).toFixed(2)} {unit}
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
      {hint && <p className="mt-1 text-[11px] leading-relaxed text-ink/45">{hint}</p>}
    </div>
  )
}

/** Log-scaled, because these quantities span five orders of magnitude. */
function LogSlider({ label, value, min, max, unit, onChange, decimals = 0, hint }) {
  const toSlider = (v) => (Math.log10(v) - Math.log10(min)) / (Math.log10(max) - Math.log10(min))
  const fromSlider = (t) => 10 ** (Math.log10(min) + t * (Math.log10(max) - Math.log10(min)))
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <p className="label">{label}</p>
        <span className="font-mono text-sm">
          {Number(value).toFixed(decimals)} {unit}
        </span>
      </div>
      <input
        type="range"
        min={0}
        max={1}
        step={0.001}
        value={toSlider(value)}
        onChange={(e) => onChange(fromSlider(Number(e.target.value)))}
        className="mt-2 w-full accent-ink"
      />
      {hint && <p className="mt-1 text-[11px] leading-relaxed text-ink/45">{hint}</p>}
    </div>
  )
}
