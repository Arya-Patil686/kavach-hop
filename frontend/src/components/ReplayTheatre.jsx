import { motion, useReducedMotion } from 'framer-motion'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, formatDeltaV } from '../lib/api'
import Reveal from './Reveal'

/**
 * The historical replay, watched rather than quoted.
 *
 * "8,892 events, zero missed against eighteen, 6.2% fewer burns" is a sentence.
 * This is the same run, streamed: every event crosses the screen once, each
 * policy's decision lands on its own track, and the totals accumulate to the
 * figures the submission states. A missed event flares on the fixed track and
 * never on ours — which is the entire safety claim, made watchable.
 *
 * Two reference lines mark what the data permits rather than what a competitor
 * scored, because "we beat the naive rule" is a weak claim if the naive rule
 * was the wrong bar:
 *
 * - the **waste ceiling**: the share of burns the best conceivable waiting
 *   policy could avoid, bounded by how much of the wasted-burn evidence is
 *   visible before the two-day blackout;
 * - the **safety ceiling**: how many dangerous events any policy deciding on
 *   the last admissible message must miss, because their risk either never
 *   crosses the line or crosses and falls back before the final CDM.
 *
 * Every figure comes from artifacts/replay_trace.json and
 * artifacts/information_ceiling.json over the API. `make verify` fails if the
 * trace's totals and replay.json ever drift apart, so the animation cannot
 * quietly start illustrating a different experiment.
 */

/** Events pushed through per second at 1x. */
const BASE_RATE = 420

export default function ReplayTheatre({ className = '' }) {
  const [trace, setTrace] = useState(null)
  const [ceiling, setCeiling] = useState(null)
  const [cursor, setCursor] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const reduceMotion = useReducedMotion()
  const raf = useRef(null)
  const last = useRef(0)

  useEffect(() => {
    let cancelled = false
    Promise.all([api.artifact('replay_trace'), api.artifact('information_ceiling')]).then(
      ([t, c]) => {
        if (cancelled) return
        setTrace(t)
        setCeiling(c)
      },
    )
    return () => {
      cancelled = true
    }
  }, [])

  const events = trace?.events
  const total = events?.length ?? 0

  // Drive the cursor from a rAF clock rather than an interval, so the stream
  // stays smooth and a slow frame costs position rather than accumulating lag.
  useEffect(() => {
    if (!playing || !total) return undefined
    last.current = performance.now()
    const tick = (now) => {
      const dt = (now - last.current) / 1000
      last.current = now
      setCursor((c) => {
        const next = c + dt * BASE_RATE * speed
        if (next >= total) {
          setPlaying(false)
          return total
        }
        return next
      })
      raf.current = requestAnimationFrame(tick)
    }
    raf.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf.current)
  }, [playing, speed, total])

  const index = Math.floor(cursor)

  // Running totals up to the cursor. Recomputed by prefix sums so scrubbing
  // backwards is as cheap as playing forwards.
  const prefix = useMemo(() => {
    if (!events) return null
    const n = events.length
    const out = {
      kBurns: new Int32Array(n + 1),
      fBurns: new Int32Array(n + 1),
      kDv: new Float64Array(n + 1),
      fDv: new Float64Array(n + 1),
      kMissed: new Int32Array(n + 1),
      fMissed: new Int32Array(n + 1),
      highRisk: new Int32Array(n + 1),
    }
    for (let i = 0; i < n; i += 1) {
      const e = events[i]
      out.kBurns[i + 1] = out.kBurns[i] + (e.kavach.action === 'manoeuvre' ? 1 : 0)
      out.fBurns[i + 1] = out.fBurns[i] + (e.fixed.action === 'manoeuvre' ? 1 : 0)
      out.kDv[i + 1] = out.kDv[i] + e.kavach.delta_v_m_s
      out.fDv[i + 1] = out.fDv[i] + e.fixed.delta_v_m_s
      out.kMissed[i + 1] = out.kMissed[i] + (e.kavach.missed ? 1 : 0)
      out.fMissed[i + 1] = out.fMissed[i] + (e.fixed.missed ? 1 : 0)
      out.highRisk[i + 1] = out.highRisk[i] + (e.high_risk ? 1 : 0)
    }
    return out
  }, [events])

  const start = useCallback(() => {
    if (!total) return
    if (cursor >= total) setCursor(0)
    setPlaying(true)
  }, [cursor, total])

  if (!trace || !ceiling) {
    return (
      <Reveal y={20} className={className}>
        <div className="card p-8">
          <p className="label">historical replay</p>
          <p className="mt-2 text-sm text-ink/55">
            Trace unavailable — run <span className="font-mono">make replay</span> to
            generate <span className="font-mono">artifacts/replay_trace.json</span>.
          </p>
        </div>
      </Reveal>
    )
  }

  const k = {
    burns: prefix.kBurns[index],
    dv: prefix.kDv[index],
    missed: prefix.kMissed[index],
  }
  const f = {
    burns: prefix.fBurns[index],
    dv: prefix.fDv[index],
    missed: prefix.fMissed[index],
  }
  const burnCut = f.burns ? (100 * (f.burns - k.burns)) / f.burns : 0
  const dvCut = f.dv ? (100 * (f.dv - k.dv)) / f.dv : 0

  // The window of events currently crossing the screen.
  const WINDOW = 60
  const window0 = Math.max(0, index - WINDOW)
  const visible = events.slice(window0, index)

  return (
    <Reveal y={20} className={className}>
      <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="label">objective O5 · historical replay</p>
          <h3 className="mt-1 font-display text-3xl">
            {trace.n_events.toLocaleString()} events, decided twice
          </h3>
        </div>
        <p className="max-w-md text-xs leading-relaxed text-ink/55">
          The same corpus run through both policies, message by message. Red
          flares are dangerous events the policy never acted on. Watch which
          track they appear on.
        </p>
      </div>

      <div className="card overflow-hidden">
        {/* Transport */}
        <div className="flex flex-wrap items-center gap-3 border-b border-ink/[0.07] px-6 py-4">
          <button
            type="button"
            onClick={() => (playing ? setPlaying(false) : start())}
            className="pill-dark !px-5 !py-2 !text-xs"
          >
            {playing ? 'pause' : cursor >= total ? 'replay' : 'run the corpus'}
          </button>
          <button
            type="button"
            onClick={() => {
              setPlaying(false)
              setCursor(0)
            }}
            className="pill-ghost !px-4 !py-2 !text-xs"
          >
            reset
          </button>
          <div className="flex gap-1">
            {[1, 4, 16].map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => setSpeed(s)}
                className={
                  speed === s
                    ? 'pill-dark !px-3 !py-1.5 !text-[11px]'
                    : 'pill-ghost !px-3 !py-1.5 !text-[11px]'
                }
              >
                {s}×
              </button>
            ))}
          </div>
          <input
            type="range"
            min={0}
            max={total}
            step={1}
            value={index}
            onChange={(e) => {
              setPlaying(false)
              setCursor(Number(e.target.value))
            }}
            className="ml-auto w-full max-w-xs accent-ink"
            aria-label="scrub the replay"
          />
          <span className="font-mono text-xs text-ink/55">
            {index.toLocaleString()} / {total.toLocaleString()}
          </span>
        </div>

        {/* The two tracks */}
        <div className="space-y-3 px-6 py-6">
          <Track
            name="fixed threshold"
            subtitle="burn on the first message above the line"
            events={visible}
            side="fixed"
            reduceMotion={reduceMotion}
            burns={f.burns}
            dv={f.dv}
            missed={f.missed}
            tone="ember"
          />
          <Track
            name="KAVACH"
            subtitle="burn only when waiting stops being worth it"
            events={visible}
            side="kavach"
            reduceMotion={reduceMotion}
            burns={k.burns}
            dv={k.dv}
            missed={k.missed}
            tone="signal"
          />
        </div>

        {/* Running comparison */}
        <div className="grid grid-cols-2 gap-px border-t border-ink/[0.07] bg-ink/[0.06] md:grid-cols-4">
          <Cell label="burns avoided" value={`${(f.burns - k.burns).toLocaleString()}`}
                note={`${burnCut.toFixed(1)}% fewer`} />
          <Cell label="propellant saved" value={formatDeltaV(f.dv - k.dv)}
                note={`${dvCut.toFixed(1)}% less`} />
          <Cell label="missed — fixed" value={f.missed} tone={f.missed ? 'text-ember' : ''} />
          <Cell label="missed — KAVACH" value={k.missed}
                tone={k.missed ? 'text-ember' : 'text-signal'} />
        </div>

        {/* Ceilings */}
        <div className="border-t border-ink/[0.07] px-6 py-5">
          <p className="label">what the information permits</p>
          <div className="mt-3 space-y-4">
            <CeilingBar
              label="burns avoidable by any waiting policy"
              achieved={burnCut}
              ceiling={ceiling.ceiling_burn_reduction_pct}
              format={(v) => `${v.toFixed(1)}%`}
              caption={`We avoid ${burnCut.toFixed(1)}% of the fixed policy's burns against a ${ceiling.ceiling_burn_reduction_pct.toFixed(1)}% ceiling — the rest of the wasted-burn evidence only arrives inside the two-day blackout, where nobody can act on it.`}
            />
            <div>
              <div className="flex items-baseline justify-between">
                <span className="label">
                  dangerous events a last-message decider must miss
                </span>
                <span className="font-mono text-xs">
                  <span className={k.missed ? 'text-ember' : 'text-signal'}>
                    {k.missed}
                  </span>
                  <span className="text-ink/40">
                    {' '}/ {ceiling.safety_ceiling_missed} ceiling
                  </span>
                </span>
              </div>
              <div className="relative mt-2 h-6 w-full overflow-hidden rounded-lg bg-ink/[0.05]">
                {Array.from({ length: ceiling.safety_ceiling_missed }).map((_, i) => (
                  <span
                    key={i}
                    className="absolute top-0 h-full w-px bg-ember/25"
                    style={{ left: `${((i + 1) / ceiling.safety_ceiling_missed) * 100}%` }}
                  />
                ))}
                <motion.div
                  className="h-full rounded-lg bg-signal/25"
                  animate={{
                    width: `${(k.missed / Math.max(ceiling.safety_ceiling_missed, 1)) * 100}%`,
                  }}
                  transition={{ duration: 0.4 }}
                />
                <span className="absolute inset-0 flex items-center px-3 font-mono text-[11px] text-ink/70">
                  {k.missed === 0
                    ? 'zero missed — below what the admissible data alone permits'
                    : `${k.missed} missed`}
                </span>
              </div>
              <p className="mt-2 text-[11px] leading-relaxed text-ink/50">
                Of {ceiling.n_dangerous_events} dangerous events,{' '}
                {ceiling.n_never_crosses_threshold} never cross the threshold in
                admissible data and {ceiling.n_spike_then_dip} cross and fall back
                before the last CDM. A policy that only reads the final message
                therefore misses {ceiling.safety_ceiling_missed} however good its
                model is. Escalation is what buys past that bound: an event the
                model cannot resolve goes to a human instead of being silently
                accepted.
              </p>
            </div>
          </div>
        </div>
      </div>
    </Reveal>
  )
}

function Track({ name, subtitle, events, side, burns, dv, missed, tone, reduceMotion }) {
  const accent = tone === 'ember' ? '#C4462F' : '#1F7A5A'
  return (
    <div className="rounded-2xl border border-ink/[0.07] bg-cream/40 px-4 py-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <span className="font-display text-lg">{name}</span>
          <span className="ml-2 text-[11px] text-ink/45">{subtitle}</span>
        </div>
        <div className="flex gap-4 font-mono text-[11px]">
          <span>
            <span className="text-ink/45">burns </span>
            {burns.toLocaleString()}
          </span>
          <span>
            <span className="text-ink/45">Δv </span>
            {formatDeltaV(dv)}
          </span>
          <span className={missed ? 'text-ember' : 'text-signal'}>
            <span className="text-ink/45">missed </span>
            {missed}
          </span>
        </div>
      </div>

      {/* The stream. Events enter at the right and age out to the left. */}
      <div className="relative mt-2 h-12 overflow-hidden">
        {events.map((e, i) => {
          const d = e[side]
          const isMiss = d.missed
          const isBurn = d.action === 'manoeuvre'
          const isEscalate = d.action === 'escalate'
          const x = (i / 60) * 100
          return (
            <span
              key={e.event_id}
              className="absolute top-1/2 -translate-y-1/2 rounded-full"
              style={{
                left: `${x}%`,
                width: isMiss ? 9 : isBurn ? 6 : 3,
                height: isMiss ? 9 : isBurn ? 6 : 3,
                background: isMiss
                  ? '#C4462F'
                  : isBurn
                    ? accent
                    : isEscalate
                      ? '#C8B49A'
                      : 'rgba(20,18,16,0.16)',
                boxShadow: isMiss && !reduceMotion ? '0 0 12px 3px rgba(196,70,47,0.55)' : 'none',
                opacity: 0.35 + 0.65 * (i / 60),
              }}
              title={`event ${e.event_id}: ${d.action}${isMiss ? ' — MISSED' : ''}`}
            />
          )
        })}
      </div>

      <div className="flex gap-3 text-[10px] text-ink/40">
        <Dot colour={accent} label="burn" />
        <Dot colour="#C8B49A" label="escalate" />
        <Dot colour="rgba(20,18,16,0.16)" label="no action" />
        <Dot colour="#C4462F" label="missed high-risk" />
      </div>
    </div>
  )
}

function Dot({ colour, label }) {
  return (
    <span className="flex items-center gap-1">
      <span className="inline-block h-1.5 w-1.5 rounded-full" style={{ background: colour }} />
      {label}
    </span>
  )
}

function Cell({ label, value, note, tone = '' }) {
  return (
    <div className="bg-cream px-5 py-4">
      <p className="label">{label}</p>
      <p className={`mt-1 font-display text-2xl ${tone}`}>{value}</p>
      {note && <p className="font-mono text-[10px] text-ink/45">{note}</p>}
    </div>
  )
}

function CeilingBar({ label, achieved, ceiling, format, caption }) {
  const pct = Math.min((achieved / Math.max(ceiling, 1e-9)) * 100, 100)
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <span className="label">{label}</span>
        <span className="font-mono text-xs">
          {format(achieved)}
          <span className="text-ink/40"> / {format(ceiling)} ceiling</span>
        </span>
      </div>
      <div className="relative mt-2 h-6 w-full overflow-hidden rounded-lg bg-ink/[0.05]">
        <motion.div
          className="h-full rounded-lg bg-moss/30"
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.4 }}
        />
        <span className="absolute right-0 top-0 h-full w-px bg-ink/40" />
      </div>
      <p className="mt-2 text-[11px] leading-relaxed text-ink/50">{caption}</p>
    </div>
  )
}
