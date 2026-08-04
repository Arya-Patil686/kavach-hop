import { motion } from 'framer-motion'
import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import CountUp from './CountUp'
import Reveal from './Reveal'

/**
 * Calibration, with the caveat inline rather than in a footnote.
 *
 * Two expected calibration errors are reported here and they differ by an
 * order of magnitude, so quoting either without the other would be a choice
 * about which impression to leave. The PIT-based figure (~0.13) is inflated by
 * a measurement artefact: four events in five land exactly on the -30 risk
 * floor, which is an atom, and a continuous density evaluated at an atom
 * returns a CDF near 0.5 no matter how good the forecast is. The binary ECE on
 * P(final risk >= threshold) has no atom problem, is a plain probability, and
 * is the exact quantity the decision engine consumes.
 *
 * Every number and both curves are read from artifacts/calibration.json over
 * the API. Nothing here is transcribed.
 */
export default function CalibrationPanel({ className = '' }) {
  const [data, setData] = useState(null)
  const [split, setSplit] = useState('test')

  useEffect(() => {
    let cancelled = false
    api.artifact('calibration').then((payload) => {
      if (!cancelled) setData(payload)
    })
    return () => {
      cancelled = true
    }
  }, [])

  const current = data?.[split]

  return (
    <Reveal y={20} className={className}>
      <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="label">objective O2 · calibration</p>
          <h3 className="mt-1 font-display text-3xl">
            Two numbers, and which one to believe
          </h3>
        </div>
        <div className="flex gap-2">
          {['val', 'test'].map((name) => (
            <button
              key={name}
              type="button"
              onClick={() => setSplit(name)}
              className={
                split === name
                  ? 'pill-dark !px-3 !py-1.5 !text-xs'
                  : 'pill-ghost !px-3 !py-1.5 !text-xs transition-transform hover:scale-[1.04]'
              }
            >
              {name}
            </button>
          ))}
        </div>
      </div>

      {!current ? (
        <div className="card p-6">
          <p className="text-sm text-ink/55">
            Calibration artefact unavailable — run <span className="font-mono">make calibration</span>.
          </p>
        </div>
      ) : (
        <div className="grid gap-4 lg:grid-cols-5">
          <div className="card p-6 lg:col-span-3">
            <ReliabilityDiagram
              curve={current.reliability_curve}
              binary={current.binary_calibration_high_risk}
            />
          </div>

          <div className="lg:col-span-2 space-y-4">
            <motion.div
              layout
              className="card border-l-2 border-l-ink/15 p-6"
            >
              <p className="label">PIT-based ECE</p>
              <p className="mt-1 font-display text-4xl text-ink/45">
                <CountUp value={current.expected_calibration_error} decimals={3} />
              </p>
              <p className="mt-3 text-xs leading-relaxed text-ink/55">
                Inflated by a measurement artefact, not by a bad forecast. Most
                events land exactly on the <span className="font-mono">-30</span>{' '}
                floor — an atom — and a continuous density evaluated at an atom
                returns a PIT near 0.5 however good the model is. Mean PIT here
                is {current.mean_pit.toFixed(3)}, against 0.5 for an unbiased
                forecast.
              </p>
            </motion.div>

            <motion.div
              layout
              className="card border-l-2 border-l-signal p-6 ring-1 ring-signal/20"
            >
              <p className="label">ECE on P(risk ≥ threshold)</p>
              <p className="mt-1 font-display text-4xl text-signal">
                <CountUp
                  value={current.binary_calibration_high_risk.expected_calibration_error}
                  decimals={3}
                />
              </p>
              <p className="mt-3 text-xs leading-relaxed text-ink/55">
                No atom problem, a plain binary probability, and the exact
                quantity the decision engine consumes. This is the number that
                matters — quote it, and be ready to explain the other one.
              </p>
              <p className="mt-3 border-t border-ink/10 pt-3 font-mono text-[11px] text-ink/45">
                {current.n_events.toLocaleString()} events ·{' '}
                {current.n_high_risk} high risk
              </p>
            </motion.div>
          </div>
        </div>
      )}
    </Reveal>
  )
}

/**
 * Both curves on one pair of axes.
 *
 * The diagonal is perfect calibration. The PIT curve's departure from it is
 * the atom artefact; the binary points sitting on it are the claim.
 */
function ReliabilityDiagram({ curve, binary }) {
  const W = 380
  const H = 300
  const pad = { l: 42, r: 12, t: 12, b: 34 }
  const iw = W - pad.l - pad.r
  const ih = H - pad.t - pad.b

  const x = (v) => pad.l + v * iw
  const y = (v) => pad.t + (1 - v) * ih

  const pitPath = curve.nominal
    .map((n, i) => `${i === 0 ? 'M' : 'L'} ${x(n).toFixed(1)} ${y(curve.empirical[i]).toFixed(1)}`)
    .join(' ')

  const maxCount = Math.max(...binary.counts, 1)

  return (
    <div>
      <div className="mb-2 flex items-baseline justify-between">
        <p className="label">reliability</p>
        <span className="font-mono text-[10px] text-ink/45">
          diagonal = perfectly calibrated
        </span>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img"
           aria-label="Reliability diagram: PIT curve and binary calibration points">
        {/* grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={x(t)} y1={pad.t} x2={x(t)} y2={pad.t + ih}
                  stroke="#141210" strokeOpacity="0.06" />
            <line x1={pad.l} y1={y(t)} x2={pad.l + iw} y2={y(t)}
                  stroke="#141210" strokeOpacity="0.06" />
            <text x={x(t)} y={H - 12} fontSize="9" textAnchor="middle"
                  fill="#141210" fillOpacity="0.4">{t}</text>
            <text x={pad.l - 8} y={y(t) + 3} fontSize="9" textAnchor="end"
                  fill="#141210" fillOpacity="0.4">{t}</text>
          </g>
        ))}

        {/* perfect calibration */}
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)}
              stroke="#141210" strokeOpacity="0.35" strokeDasharray="4 3" />

        {/* histogram of how many events fall in each binary bin */}
        {binary.counts.map((count, i) => {
          const x0 = x(binary.bin_edges[i])
          const x1 = x(binary.bin_edges[i + 1])
          const h = (count / maxCount) * ih * 0.22
          return (
            <motion.rect
              key={i}
              x={x0 + 1}
              width={Math.max(x1 - x0 - 2, 1)}
              y={pad.t + ih - h}
              height={h}
              fill="#141210"
              fillOpacity="0.07"
              initial={{ height: 0, y: pad.t + ih }}
              whileInView={{ height: h, y: pad.t + ih - h }}
              viewport={{ once: true }}
              transition={{ duration: 0.6, delay: 0.15 + i * 0.03, ease: [0.22, 1, 0.36, 1] }}
            />
          )
        })}

        {/* PIT curve — draws itself */}
        <motion.path
          d={pitPath}
          fill="none"
          stroke="#141210"
          strokeOpacity="0.4"
          strokeWidth="1.6"
          initial={{ pathLength: 0 }}
          whileInView={{ pathLength: 1 }}
          viewport={{ once: true }}
          transition={{ duration: 1.2, ease: [0.22, 1, 0.36, 1] }}
        />

        {/* binary calibration points */}
        {binary.predicted_mean.map((p, i) =>
          binary.counts[i] > 0 ? (
            <motion.circle
              key={i}
              cx={x(p)}
              cy={y(binary.observed_frequency[i])}
              r={4}
              fill="#1F7A5A"
              initial={{ opacity: 0, scale: 0 }}
              whileInView={{ opacity: 1, scale: 1 }}
              viewport={{ once: true }}
              transition={{ duration: 0.4, delay: 0.5 + i * 0.05 }}
            />
          ) : null,
        )}

        <text x={pad.l + iw / 2} y={H - 1} fontSize="9" textAnchor="middle"
              fill="#141210" fillOpacity="0.45">
          predicted probability
        </text>
      </svg>

      <div className="mt-2 flex flex-wrap gap-4">
        <Legend colour="#1F7A5A" label="P(risk ≥ threshold) — what the engine uses" />
        <Legend colour="#141210" faded label="PIT curve — distorted by the floor atom" />
      </div>
    </div>
  )
}

function Legend({ colour, label, faded }) {
  return (
    <span className="flex items-center gap-1.5 text-[10px] text-ink/55">
      <span
        className="inline-block h-2 w-2 rounded-full"
        style={{ background: colour, opacity: faded ? 0.4 : 1 }}
      />
      {label}
    </span>
  )
}
