import Reveal from './Reveal'
import {
  Area,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

/**
 * The risk timeline: CDM history assembled from successive messages, a shaded
 * forecast band showing where the risk is heading, and the decision deadline
 * marked.
 *
 * The x-axis runs *backwards* -- from seven days before closest approach down
 * to zero -- because that is how an operator experiences the event: a countdown,
 * not an elapsed time.
 */
export default function RiskTimeline({ assessment, unavailable = false, className = '' }) {
  if (!assessment) return <TimelineSkeleton className={className} unavailable={unavailable} />

  const history = (assessment.risk_history ?? []).map((point) => ({
    ttc: point.time_to_tca,
    risk: point.risk,
  }))

  const forecast = assessment.forecast ?? {}
  const quantiles = forecast.quantiles ?? {}
  const deadlineDays = assessment.decision?.decision_deadline_days ?? 0
  const nextCdm =
    (assessment.time_to_tca_days ?? 0) - (assessment.decision?.next_cdm_expected_days ?? 0)

  const lastTtc = history.length ? history[history.length - 1].ttc : 2
  const q05 = quantiles.q05 ?? forecast.mean - 2
  const q25 = quantiles.q25 ?? forecast.mean - 1
  const q75 = quantiles.q75 ?? forecast.mean + 1
  const q95 = quantiles.q95 ?? forecast.mean + 2

  // The forecast band is drawn from the last observed message forward to
  // closest approach: the region where we have no data and are extrapolating.
  const band = [
    {
      ttc: lastTtc,
      risk: history.length ? history[history.length - 1].risk : forecast.mean,
      outer: [
        history.length ? history[history.length - 1].risk : forecast.mean,
        history.length ? history[history.length - 1].risk : forecast.mean,
      ],
      inner: [
        history.length ? history[history.length - 1].risk : forecast.mean,
        history.length ? history[history.length - 1].risk : forecast.mean,
      ],
      forecast: history.length ? history[history.length - 1].risk : forecast.mean,
    },
    {
      ttc: 0,
      outer: [q05, q95],
      inner: [q25, q75],
      forecast: forecast.mean,
    },
  ]

  const merged = [
    ...history.map((h) => ({ ...h, outer: null, inner: null, forecast: null })),
    ...band.slice(1),
  ]
  // Stitch the band onto the final observation so the shading starts there.
  if (history.length) {
    merged[history.length - 1] = { ...merged[history.length - 1], ...band[0] }
  }

  const allValues = [...history.map((h) => h.risk), q05, q95, -6]
  const yMin = Math.floor(Math.min(...allValues) - 0.6)
  const yMax = Math.ceil(Math.max(...allValues) + 0.6)

  return (
    <Reveal y={16} className={className}>
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <p className="label">risk evolution</p>
          <h3 className="font-display text-2xl">Where this event is heading</h3>
        </div>
        <div className="flex items-center gap-4">
          <LegendDot className="bg-ink" label="observed" />
          <LegendDot className="bg-moss/40" label="forecast band" />
          <LegendDot className="bg-ember" label="high-risk threshold" />
        </div>
      </div>

      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={merged} margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
            <defs>
              <linearGradient id="bandOuter" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#5A6B4B" stopOpacity={0.22} />
                <stop offset="100%" stopColor="#5A6B4B" stopOpacity={0.06} />
              </linearGradient>
            </defs>

            <XAxis
              dataKey="ttc"
              type="number"
              // Reversed: the countdown runs toward closest approach at zero.
              domain={[7, 0]}
              reversed={false}
              tickFormatter={(v) => `${v.toFixed(0)}d`}
              stroke="#14121055"
              tick={{ fontSize: 11, fontFamily: 'JetBrains Mono' }}
              axisLine={false}
              tickLine={false}
              label={{
                value: 'time to closest approach',
                position: 'insideBottom',
                offset: -4,
                style: { fontSize: 10, fill: '#14121070', letterSpacing: '0.1em' },
              }}
            />
            <YAxis
              domain={[yMin, yMax]}
              tickFormatter={(v) => `1e${v.toFixed(0)}`}
              stroke="#14121055"
              tick={{ fontSize: 11, fontFamily: 'JetBrains Mono' }}
              axisLine={false}
              tickLine={false}
              width={56}
            />

            <Tooltip
              contentStyle={{
                background: '#FBF5EA',
                border: '1px solid rgba(20,18,16,0.12)',
                borderRadius: 12,
                fontSize: 12,
              }}
              formatter={(value, name) => {
                if (Array.isArray(value)) {
                  return [`1e${value[0].toFixed(1)} – 1e${value[1].toFixed(1)}`, name]
                }
                return [`1e${Number(value).toFixed(2)}`, name]
              }}
              labelFormatter={(v) => `${Number(v).toFixed(2)} days to closest approach`}
            />

            <Area
              dataKey="outer"
              stroke="none"
              fill="url(#bandOuter)"
              isAnimationActive
              animationDuration={900}
              name="90% interval"
            />
            <Area
              dataKey="inner"
              stroke="none"
              fill="#5A6B4B"
              fillOpacity={0.2}
              isAnimationActive
              animationDuration={900}
              name="50% interval"
            />

            <ReferenceLine
              y={-6}
              stroke="#C4462F"
              strokeDasharray="4 4"
              strokeOpacity={0.8}
              label={{
                value: 'high risk (1e-6)',
                position: 'insideTopRight',
                style: { fontSize: 10, fill: '#C4462F' },
              }}
            />
            <ReferenceLine
              x={deadlineDays}
              stroke="#141210"
              strokeDasharray="2 4"
              strokeOpacity={0.55}
              label={{
                value: 'decision deadline',
                position: 'insideTopLeft',
                angle: -90,
                style: { fontSize: 10, fill: '#141210AA' },
              }}
            />
            {nextCdm > 0 && (
              <ReferenceLine
                x={nextCdm}
                stroke="#5A6B4B"
                strokeDasharray="1 3"
                strokeOpacity={0.7}
                label={{
                  value: 'next CDM',
                  position: 'insideBottomLeft',
                  style: { fontSize: 10, fill: '#5A6B4B' },
                }}
              />
            )}

            <Line
              dataKey="risk"
              stroke="#141210"
              strokeWidth={2}
              dot={{ r: 2.5, fill: '#141210' }}
              activeDot={{ r: 4 }}
              connectNulls={false}
              isAnimationActive
              animationDuration={1100}
              name="observed risk"
            />
            <Line
              dataKey="forecast"
              stroke="#5A6B4B"
              strokeWidth={2}
              strokeDasharray="5 4"
              dot={false}
              connectNulls
              isAnimationActive
              animationDuration={1100}
              name="forecast mean"
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      <p className="mt-3 text-xs leading-relaxed text-ink/55">
        Each point is one conjunction message. The shaded band is the predicted
        distribution of final risk, not a point estimate — it is what the decision
        engine consumes. Nothing inside two days of closest approach is used as
        input; that is ESA&rsquo;s rule and it mirrors the real planning horizon.
      </p>
    </Reveal>
  )
}

function LegendDot({ className, label }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className={`inline-block h-1.5 w-4 rounded-full ${className}`} />
      <span className="label">{label}</span>
    </span>
  )
}

function TimelineSkeleton({ className, unavailable }) {
  return (
    <div className={`${className} flex h-72 items-center justify-center`}>
      <span className="label max-w-xs text-center leading-relaxed">
        {unavailable ? 'no forecast — no backend attached' : 'awaiting assessment'}
      </span>
    </div>
  )
}
