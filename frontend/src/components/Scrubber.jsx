import { motion } from 'framer-motion'
import { useCallback, useEffect, useRef } from 'react'
import Reveal from './Reveal'

/**
 * The time scrubber: walk the conjunction message by message, exactly as the
 * operator lived through it.
 *
 * Each position re-runs the engine with the history truncated to that point, so
 * what it shows is the recommendation that would genuinely have been made then
 * — not a replay of a stored answer. On the demonstration event the first five
 * messages sit at 1e-11 and read WAIT; the orbit determination then improves,
 * the covariance halves, the risk jumps six orders of magnitude, and the card
 * flips to a specific burn.
 */

const ACTION_COLOUR = {
  wait: 'bg-moss',
  manoeuvre: 'bg-ember',
  escalate: 'bg-clay',
}

export default function Scrubber({
  messages,
  index,
  onIndex,
  decisions,
  playing,
  onPlayToggle,
  unavailable = false,
  className = '',
}) {
  const timer = useRef(null)

  const step = useCallback(() => {
    onIndex((current) => (current >= messages.length - 1 ? current : current + 1))
  }, [messages.length, onIndex])

  useEffect(() => {
    if (!playing) {
      clearInterval(timer.current)
      return undefined
    }
    timer.current = setInterval(step, 1400)
    return () => clearInterval(timer.current)
  }, [playing, step])

  useEffect(() => {
    if (playing && index >= messages.length - 1) onPlayToggle(false)
  }, [playing, index, messages.length, onPlayToggle])

  if (!messages?.length) {
    // "loading…" is only true while something is actually on its way. With no
    // backend it would sit there forever implying otherwise, which on a static
    // deployment is the difference between an honest empty state and a page
    // that looks broken.
    return (
      <div className={`${className} flex h-24 items-center justify-center`}>
        <span className="label">
          {unavailable
            ? 'conjunction messages unavailable — no backend'
            : 'loading conjunction messages…'}
        </span>
      </div>
    )
  }

  const current = messages[index]
  const shown = index + 1

  return (
    <Reveal y={14} className={className}>
      <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="label">advance the clock</p>
          <h3 className="mt-1 font-display text-2xl">
            Message {shown} of {messages.length}
          </h3>
        </div>
        <div className="flex items-center gap-3">
          <div className="text-right">
            <p className="label">time to closest approach</p>
            <p className="font-mono text-lg leading-none">
              {current.time_to_tca.toFixed(2)} d
            </p>
          </div>
          <button
            type="button"
            onClick={() => onPlayToggle(!playing)}
            className={playing ? 'pill-ghost' : 'pill-dark'}
          >
            {playing ? '❚❚ pause' : '▶ play the event'}
          </button>
        </div>
      </div>

      {/* The track. Each tick is one CDM, coloured by what the engine decided
          there, so the whole decision history is legible at a glance. */}
      <div className="relative">
        <div className="flex h-14 items-end gap-1">
          {messages.map((message, i) => {
            const decision = decisions?.[i]
            const active = i === index
            const seen = i <= index
            const height = 18 + Math.min(Math.max((message.risk + 12) * 4, 0), 34)
            return (
              <button
                key={i}
                type="button"
                onClick={() => onIndex(i)}
                title={`message ${i + 1}: risk 1e${message.risk.toFixed(1)} at T-${message.time_to_tca.toFixed(2)}d`}
                className="group relative flex-1"
                style={{ height: '100%' }}
              >
                <motion.span
                  layout
                  className={`absolute bottom-0 w-full rounded-t-sm transition-opacity ${
                    decision ? ACTION_COLOUR[decision] ?? 'bg-ink/30' : 'bg-ink/20'
                  } ${seen ? 'opacity-90' : 'opacity-25'} ${active ? 'ring-2 ring-ink ring-offset-1 ring-offset-cream' : ''}`}
                  style={{ height: `${height}px` }}
                />
              </button>
            )
          })}
        </div>

        <input
          type="range"
          min={0}
          max={messages.length - 1}
          step={1}
          value={index}
          onChange={(e) => onIndex(Number(e.target.value))}
          className="mt-2 w-full accent-ink"
          aria-label="conjunction message"
        />
      </div>

      <div className="mt-3 grid grid-cols-2 gap-4 sm:grid-cols-4">
        <Readout label="reported risk" value={`1e${current.risk.toFixed(2)}`} />
        <Readout label="miss distance" value={`${current.miss_distance_km.toFixed(3)} km`} />
        <Readout
          label="secondary σ along-track"
          value={
            current.secondary_sigma_t_m != null
              ? `${(current.secondary_sigma_t_m / 1000).toFixed(2)} km`
              : '—'
          }
          hint="watch this contract"
        />
        <Readout label="secondary class" value={current.object_type} />
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-3">
        <Legend colour="bg-moss" label="wait" />
        <Legend colour="bg-ember" label="manoeuvre" />
        <Legend colour="bg-clay" label="escalate" />
        <span className="label ml-auto">
          bar height is reported risk · click any message to jump
        </span>
      </div>
    </Reveal>
  )
}

function Readout({ label, value, hint }) {
  return (
    <div>
      <p className="label">{label}</p>
      <p className="mt-1 font-mono text-sm">{value}</p>
      {hint && <p className="text-[10px] text-ink/40">{hint}</p>}
    </div>
  )
}

function Legend({ colour, label }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className={`inline-block h-2 w-3 rounded-sm ${colour}`} />
      <span className="label">{label}</span>
    </span>
  )
}
