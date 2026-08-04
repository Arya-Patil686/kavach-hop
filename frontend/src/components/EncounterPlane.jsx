import { motion } from 'framer-motion'

/**
 * The encounter plane, drawn to scale.
 *
 * This is where the collision probability actually lives, and it is the one
 * picture that makes the physics legible: a covariance ellipse, a hard-body
 * disc, and the miss vector between them. The probability is the fraction of
 * that Gaussian lying inside the disc.
 *
 * Real conjunctions look nothing like the textbook circle. On the demonstration
 * event the ellipse is about 1.05 km by 40 m — a 26:1 sliver — because the
 * secondary's along-track uncertainty dominates and projects into the plane.
 * Drawing it to scale is the point; normalising the axes would hide exactly the
 * asymmetry that decides the answer.
 */
export default function EncounterPlane({ geometry, manoeuvred, className = '' }) {
  if (!geometry?.before) {
    return (
      <div className={`${className} flex items-center justify-center`}>
        <span className="label">no geometry</span>
      </div>
    )
  }

  const state = manoeuvred && geometry.after ? geometry.after : geometry.before
  const { sigma_x_km: sx, sigma_y_km: sy, miss_x_km: mx, miss_y_km: my } = state
  const hbrKm = (geometry.hard_body_radius_m ?? 5) / 1000

  // Frame the view on whichever is larger: the 3-sigma ellipse or the miss.
  const extent = Math.max(3 * sx, Math.abs(mx) * 1.35, 3 * sy, Math.abs(my) * 1.35, hbrKm * 4)
  const W = 320
  const H = 210
  const scale = Math.min(W / (2.2 * extent), H / (2.2 * extent))
  const cx = W / 2
  const cy = H / 2

  // The hard-body disc sits at the origin; the ellipse is centred on the miss
  // vector. That is the convention the integral is written in.
  const ex = cx + mx * scale
  const ey = cy - my * scale
  const hbrPx = Math.max(hbrKm * scale, 2.5)

  const sigmaRings = [1, 2, 3]

  return (
    <div className={className}>
      <div className="mb-2 flex items-baseline justify-between">
        <p className="label">encounter plane</p>
        <span className="font-mono text-[10px] text-ink/45">
          σ {(sx * 1000).toFixed(0)} × {(sy * 1000).toFixed(0)} m
        </span>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img"
           aria-label="Encounter-plane covariance ellipse and miss vector">
        <defs>
          <radialGradient id="ellipseFill">
            <stop offset="0%" stopColor="#5A6B4B" stopOpacity="0.30" />
            <stop offset="100%" stopColor="#5A6B4B" stopOpacity="0.04" />
          </radialGradient>
        </defs>

        {/* axes */}
        <line x1={0} y1={cy} x2={W} y2={cy} stroke="#141210" strokeOpacity="0.12" />
        <line x1={cx} y1={0} x2={cx} y2={H} stroke="#141210" strokeOpacity="0.12" />

        {/* covariance ellipses at 1, 2 and 3 sigma */}
        {sigmaRings.map((k) => (
          <motion.ellipse
            key={k}
            cx={ex}
            cy={ey}
            rx={Math.max(k * sx * scale, 0.5)}
            ry={Math.max(k * sy * scale, 0.5)}
            fill={k === 1 ? 'url(#ellipseFill)' : 'none'}
            stroke="#5A6B4B"
            strokeOpacity={0.55 / k}
            strokeWidth={1.1}
            animate={{ cx: ex, cy: ey }}
            transition={{ duration: 1.1, ease: [0.22, 1, 0.36, 1] }}
          />
        ))}

        {/* miss vector, origin to ellipse centre */}
        <motion.line
          x1={cx}
          y1={cy}
          x2={ex}
          y2={ey}
          stroke={manoeuvred ? '#1F7A5A' : '#C4462F'}
          strokeWidth={1.6}
          strokeDasharray="4 3"
          animate={{ x2: ex, y2: ey }}
          transition={{ duration: 1.1, ease: [0.22, 1, 0.36, 1] }}
        />

        {/* the hard-body disc: a collision is the density inside this */}
        <circle
          cx={cx}
          cy={cy}
          r={hbrPx}
          fill={manoeuvred ? '#1F7A5A' : '#C4462F'}
          fillOpacity={0.85}
        />
        <circle cx={cx} cy={cy} r={hbrPx + 3} fill="none"
                stroke={manoeuvred ? '#1F7A5A' : '#C4462F'} strokeOpacity={0.35} />

        <text x={cx + hbrPx + 6} y={cy + 4} fontSize="9" fill="#141210" fillOpacity="0.55">
          hard body {(hbrKm * 1000).toFixed(1)} m
        </text>
        <text x={ex} y={ey - Math.max(sy * scale, 6) - 5} fontSize="9"
              textAnchor="middle" fill="#5A6B4B">
          1σ
        </text>
      </svg>

      <div className="mt-1 grid grid-cols-3 gap-2">
        <Stat label="miss" value={`${(state.miss_distance_km * 1000).toFixed(0)} m`} />
        <Stat label="mahalanobis" value={state.mahalanobis.toFixed(2)} />
        <Stat
          label="probability"
          value={state.probability.toExponential(1)}
          tone={manoeuvred ? 'text-signal' : 'text-ember'}
        />
      </div>
      <p className="mt-2 text-[10px] leading-relaxed text-ink/45">
        Drawn to scale. The probability is the share of that Gaussian falling
        inside the hard-body disc — which is why an ellipse this eccentric can
        carry real risk at a miss distance that sounds comfortable.
      </p>
    </div>
  )
}

function Stat({ label, value, tone = 'text-ink' }) {
  return (
    <div>
      <p className="label">{label}</p>
      <p className={`mt-0.5 font-mono text-xs ${tone}`}>{value}</p>
    </div>
  )
}
