import { motion } from 'framer-motion'
import { useCallback, useEffect, useRef, useState } from 'react'

import AdversarialPanel from './components/AdversarialPanel'
import AuditPanel from './components/AuditPanel'
import CalibrationPanel from './components/CalibrationPanel'
import CountUp from './components/CountUp'
import DecisionCard from './components/DecisionCard'
import EncounterPlane from './components/EncounterPlane'
import FleetBoard from './components/FleetBoard'
import Hero from './components/Hero'
import MissionControl from './components/MissionControl'
import OrbitalView from './components/OrbitalView'
import ReplayTheatre from './components/ReplayTheatre'
import Reveal from './components/Reveal'
import RiskTimeline from './components/RiskTimeline'
import Scrubber from './components/Scrubber'
import { DEFAULT_PROFILE, DEFAULT_TAU, api } from './lib/api'
import {
  BUDGET_CONTRAST,
  DEMO_EVENT,
  DEMO_PROFILE_THRESHOLD,
  FLIP,
  QUIET_EVENT,
  formatLogRisk,
  ordersOfMagnitude,
} from './lib/narrative'

const CONTEXT_STATS = [
  {
    // `count` drives the entry animation; `value` is what is actually shown
    // once it lands, so a figure like "12 / 97" or "1.5 lakh+" keeps its real
    // formatting instead of being flattened into a number that reads wrong.
    count: 1.5,
    countFormat: (n) => `${n.toFixed(1)} lakh+`,
    value: '1.5 lakh+',
    label: 'close-approach alerts concerning Indian satellites in 2025',
    source: 'ISSAR 2025',
  },
  {
    count: 20,
    countFormat: (n) => String(Math.round(n)),
    value: '20',
    label: 'avoidance manoeuvres ISRO actually executed across LEO, GEO and Chandrayaan-2',
    source: 'ISSAR 2025',
  },
  {
    value: '12 / 97',
    label: 'teams in ESA’s 2019 challenge that beat the naive risk baseline',
    source: 'Uriot et al., 2021',
  },
  {
    count: 4651,
    countFormat: (n) => Math.round(n).toLocaleString(),
    value: '4,651',
    label: 'new objects added to the orbital population in 2025, a record',
    source: 'public SSA reporting',
  },
]

const GAPS = [
  {
    title: 'Is it worth waiting?',
    body: 'The next message will shrink your uncertainty. What is that worth, and when does delay become irrecoverable? No open tool tells operators where that deadline is.',
    tone: 'bg-[#5A6B4B]',
    span: 'md:col-span-3',
    light: true,
  },
  {
    title: 'What does this cost over the mission?',
    body: 'Every conjunction is priced independently by existing tools. Delta-v is a lifetime budget. A policy that looks safe event-by-event can be quietly suicidal across a mission.',
    tone: 'bg-[#F2E9D8]',
    span: 'md:col-span-3',
  },
  {
    title: 'Should this system be answering at all?',
    body: 'Of 15,321 events in the corpus, 30 carry a final risk at or above one in ten thousand. Any model trained on this is unreliable on exactly the events that matter — so ours escalates instead of guessing.',
    tone: 'bg-[#C8B49A]',
    span: 'md:col-span-2',
  },
  {
    title: 'Built for the operators priced out of it',
    body: 'Commercial platforms solve much of this, and solve it well. They are also paid, closed, and built on proprietary catalogues. A cubesat team in Pune gets a CDM in an email and a spreadsheet.',
    tone: 'bg-[#3E4A38]',
    span: 'md:col-span-4',
    light: true,
  },
]

/** The landing event and the quiet contrast, along with every number the
 *  "what to try" panel quotes, come from artifacts/demo_narrative.json — see
 *  lib/narrative.js for why none of this is written by hand any more. */

export default function App() {
  const [health, setHealth] = useState(null)
  const [healthChecked, setHealthChecked] = useState(false)
  const [eventIds, setEventIds] = useState([])
  const [selectedId, setSelectedId] = useState(DEMO_EVENT)
  const [assessment, setAssessment] = useState(null)
  const [fleet, setFleet] = useState(null)
  const [loadingFleet, setLoadingFleet] = useState(true)
  const [loadingAssessment, setLoadingAssessment] = useState(false)
  const [manoeuvred, setManoeuvred] = useState(false)
  const [audit, setAudit] = useState(null)

  // Mission Control
  const [profile, setProfile] = useState(DEFAULT_PROFILE)
  const [tau, setTau] = useState(DEFAULT_TAU)
  const [budgetSpent, setBudgetSpent] = useState(0)

  // Scrubber
  const [messages, setMessages] = useState([])
  const [messageIndex, setMessageIndex] = useState(0)
  const [decisions, setDecisions] = useState([])
  const [playing, setPlaying] = useState(false)

  const [rankingFleet, setRankingFleet] = useState(false)

  const demoRef = useRef(null)
  const assessTicket = useRef(null)
  const fleetTicket = useRef(null)

  useEffect(() => {
    let cancelled = false
    ;(async () => {
      const h = await api.health()
      if (!cancelled) {
        setHealth(h)
        setHealthChecked(true)
      }

      const events = await api.events(24)
      if (cancelled) return
      const ids = events?.event_ids ?? []
      setEventIds(ids)
      // Deliberately does NOT override selectedId. The landing event is chosen
      // for having an arc (see DEMO_EVENT); letting the fleet ordering pick it
      // was how the demonstration ended up opening on a 1e-57 non-event.

      setAudit(await api.verifyAudit())
    })()
    return () => {
      cancelled = true
    }
  }, [])

  // Load the message list for whichever event is selected and park the
  // scrubber on the last message, which is where the decision actually bites.
  useEffect(() => {
    if (selectedId == null) return undefined
    let cancelled = false
    setManoeuvred(false)
    setBudgetSpent(0)
    ;(async () => {
      const payload = await api.messages(selectedId)
      if (cancelled) return
      const list = payload?.messages ?? []
      setMessages(list)
      setDecisions([])
      setMessageIndex(Math.max(list.length - 1, 0))
    })()
    return () => {
      cancelled = true
    }
  }, [selectedId])

  // Re-run the engine whenever the operator profile, tau or scrubber position
  // changes. Every one of these is a real call; nothing is memoised into a
  // lookup table, because the point is that the engine is genuinely deciding.
  useEffect(() => {
    if (selectedId == null || !messages.length) return undefined

    // Abort whatever is still in flight rather than trying to work out, on
    // arrival, which of several overlapping responses is still wanted. An
    // earlier version compared a monotonic ticket at resolution time and could
    // discard the response it actually needed, leaving the card showing a
    // recommendation the engine had already superseded — visible as a slider
    // that moved while the answer did not.
    assessTicket.current?.abort()
    const controller = new AbortController()
    assessTicket.current = controller

    setLoadingAssessment(true)
    ;(async () => {
      const result = await api.assessWith(
        selectedId, profile, tau, messageIndex + 1, controller.signal,
      )
      // Deliberately no `signal.aborted` guard here. The cleanup can fire
      // between the fetch resolving and this continuation running, so checking
      // the flag rejected responses that had already arrived intact — the
      // slider moved and the answer did not. An aborted fetch already surfaces
      // as a null result below, which is the only signal needed.
      setLoadingAssessment(false)
      if (!result) return // superseded or failed; keep the last good answer
      setAssessment(result)
      setManoeuvred(false)
      setDecisions((current) => {
        const next = [...current]
        next[messageIndex] = result.decision?.recommendation
        return next
      })
    })()

    return () => controller.abort()
  }, [selectedId, profile, tau, messageIndex, messages.length])

  // Re-rank the triage board whenever the operator profile or tau changes.
  // This is the whole claim behind expected-cost ordering: the ranking depends
  // on the spacecraft, so a board that never moves would be evidence against
  // it. Debounced because dragging a slider would otherwise queue one
  // multi-second ranking per pixel, and superseded by AbortController for the
  // same reason the assessment call is.
  useEffect(() => {
    const timer = setTimeout(() => {
      fleetTicket.current?.abort()
      const controller = new AbortController()
      fleetTicket.current = controller
      setRankingFleet(true)
      ;(async () => {
        const board = await api.fleetWith(profile, tau, 8, controller.signal)
        setRankingFleet(false)
        setLoadingFleet(false)
        if (!board) return // superseded or failed; keep the last good ranking
        setFleet(board)
      })()
    }, 400)
    return () => clearTimeout(timer)
  }, [profile, tau])

  const scrollToDemo = useCallback(() => {
    demoRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }, [])

  const plan = assessment?.manoeuvre
  const canBurn = Boolean(plan?.feasible)

  const applyBurn = useCallback(() => {
    if (!canBurn) return
    setManoeuvred((applied) => {
      const next = !applied
      // Deduct from the budget on apply, refund on undo, so the panel's
      // remaining-propellant figure stays honest across repeated demos.
      setBudgetSpent((spent) =>
        Math.max(next ? spent + plan.delta_v_m_s : spent - plan.delta_v_m_s, 0),
      )
      return next
    })
  }, [canBurn, plan])

  const apiUnreachable = healthChecked && health == null
  const offline = apiUnreachable || (health && !health.models_loaded)

  return (
    <div className="grain relative min-h-screen">
      <Nav onExplore={scrollToDemo} health={health} healthChecked={healthChecked} />
      <Hero onExplore={scrollToDemo} />

      {/* ---------------------------------------------------------------- */}
      <Section id="context" className="pt-24">
        <div className="grid gap-10 border-y border-ink/10 py-12 sm:grid-cols-2 lg:grid-cols-4">
          {CONTEXT_STATS.map((stat, index) => (
            <Reveal key={stat.value} delay={index * 0.08}>
              <p className="stat-number">
                {stat.count != null ? (
                  <CountUp value={stat.count} format={stat.countFormat} />
                ) : (
                  stat.value
                )}
              </p>
              <p className="mt-3 text-sm leading-relaxed text-ink/65">{stat.label}</p>
              <p className="label mt-2">{stat.source}</p>
            </Reveal>
          ))}
        </div>
      </Section>

      {/* ---------------------------------------------------------------- */}
      <Section id="gap" className="pt-24">
        <Heading
          eyebrow="the gap"
          serif="Three questions nobody"
          bold="is answering for them"
          body="Across the open literature, work terminates at a probability. Across commercial products, work continues to a recommendation — behind a paywall and a proprietary catalogue. Neither addresses what a resource-constrained operator actually faces."
        />
        <div className="mt-12 grid gap-4 md:grid-cols-6">
          {GAPS.map((gap, index) => (
            <Reveal
              key={gap.title}
              y={24}
              delay={index * 0.07}
              whileHover={{ y: -5, transition: { duration: 0.3 } }}
              className={`${gap.span} ${gap.tone} rounded-3xl p-7 md:p-8`}
            >
              <h3
                className={`font-display text-2xl leading-tight md:text-[1.7rem] ${
                  gap.light ? 'text-cream' : 'text-ink'
                }`}
              >
                {gap.title}
              </h3>
              <p
                className={`mt-3 text-sm leading-relaxed ${
                  gap.light ? 'text-cream/70' : 'text-ink/65'
                }`}
              >
                {gap.body}
              </p>
            </Reveal>
          ))}
        </div>
      </Section>

      {/* ---------------------------------------------------------------- */}
      <section ref={demoRef} id="demo" className="scroll-mt-20 px-5 pt-28">
        <div className="mx-auto max-w-6xl">
          <Heading
            eyebrow="the system"
            serif="A decision, not"
            bold="a probability"
            body="Registered spacecraft are screened against the public catalogue. When an approach crosses threshold it enters a monitored state, and every subsequent message re-forecasts where the risk is heading — and what to do about it."
          />

          {offline && <OfflineNotice error={health?.error} unreachable={apiUnreachable} />}

          {/* Orbital view + decision card + mission control */}
          <div className="mt-12 grid gap-4 lg:grid-cols-5">
            <div className="lg:col-span-3 space-y-4">
              <div className="card relative overflow-hidden">
                <div className="absolute left-5 top-5 z-10">
                  <p className="label">orbital view</p>
                  <p className="mt-1 font-display text-xl">
                    {manoeuvred ? 'Conjunction resolved' : 'Conjunction in red'}
                  </p>
                </div>
                <OrbitalView
                  manoeuvred={manoeuvred}
                  displacementKm={
                    manoeuvred && plan?.feasible
                      ? Math.abs(
                          (plan.miss_distance_after_km ?? 0) -
                            (plan.miss_distance_before_km ?? 0),
                        )
                      : 0
                  }
                  timeToTcaDays={assessment?.time_to_tca_days ?? null}
                  focusOnEncounter={manoeuvred}
                  className="h-[420px] w-full md:h-[500px]"
                />
              </div>

              <div className="card p-6">
                <Scrubber
                  messages={messages}
                  unavailable={apiUnreachable}
                  index={messageIndex}
                  onIndex={setMessageIndex}
                  decisions={decisions}
                  playing={playing}
                  onPlayToggle={setPlaying}
                />
              </div>
            </div>

            <div className="lg:col-span-2 space-y-4">
              {/* The card stays mounted and dims while a new assessment lands.
                  Swapping it for a spinner strobes badly once the sliders are
                  re-running the engine on every drag, and an AnimatePresence
                  swap here raced with rapid re-assessment and could stick. */}
              <motion.div
                animate={{ opacity: loadingAssessment ? 0.55 : 1 }}
                transition={{ duration: 0.2 }}
                className="relative"
              >
                <DecisionCard
                  assessment={assessment}
                  unavailable={apiUnreachable}
                  manoeuvred={manoeuvred}
                  onApplyManoeuvre={canBurn ? applyBurn : undefined}
                />
                {loadingAssessment && (
                  <span className="label absolute right-5 top-5">re-running engine…</span>
                )}
              </motion.div>

              <div className="card p-6">
                <EncounterPlane
                  geometry={assessment?.geometry}
                  manoeuvred={manoeuvred}
                />
              </div>
            </div>
          </div>

          <div className="card mt-4 p-6 md:p-8">
            <RiskTimeline assessment={assessment} unavailable={apiUnreachable} />
          </div>

          {/* Mission Control */}
          <div className="mt-4 grid gap-4 lg:grid-cols-5">
            <MissionControl
              className="lg:col-span-2"
              profile={profile}
              tau={tau}
              onProfileChange={setProfile}
              onTauChange={setTau}
              onReset={() => {
                setProfile(DEFAULT_PROFILE)
                setTau(DEFAULT_TAU)
                setBudgetSpent(0)
                setManoeuvred(false)
              }}
              busy={loadingAssessment}
              budgetSpent={budgetSpent}
            />

            <Reveal y={18} className="card p-6 lg:col-span-3">
              <p className="label">what to try</p>
              <h3 className="mt-1 font-display text-2xl">
                The recommendation is not a lookup
              </h3>
              <ul className="mt-4 space-y-3 text-sm leading-relaxed text-ink/75">
                <li className="flex gap-3">
                  <span className="mt-[7px] h-1.5 w-1.5 shrink-0 rounded-full bg-ember" />
                  <span>
                    <strong>
                      Drag the delta-v budget down to {BUDGET_CONTRAST.contrast} m/s.
                    </strong>{' '}
                    The same event, the same threshold, and the engine stops
                    recommending the burn — it{' '}
                    {BUDGET_CONTRAST.recommendation === 'escalate'
                      ? 'hands the call to a human'
                      : 'waits'}{' '}
                    instead, because propellant is priced as a lifetime resource and a
                    fuel-poor cubesat cannot justify spending it here. The burn returns
                    at {BUDGET_CONTRAST.manoeuvresAt} m/s. That is novelty N3, and it is
                    the difference between a per-event tool and this one.
                  </span>
                </li>
                <li className="flex gap-3">
                  <span className="mt-[7px] h-1.5 w-1.5 shrink-0 rounded-full bg-moss" />
                  <span>
                    <strong>Scrub back to message {FLIP.before}</strong> (T-
                    {FLIP.timeBefore.toFixed(2)} d). Reported risk sits at{' '}
                    {formatLogRisk(FLIP.riskBefore)} and the card reads{' '}
                    {FLIP.from.toUpperCase()}. Step to message {FLIP.at} and the orbit
                    determination sharpens the secondary&rsquo;s covariance, the reported
                    risk jumps to {formatLogRisk(FLIP.riskAfter)} —{' '}
                    {ordersOfMagnitude(FLIP.jumpOrders)} orders of magnitude in a single
                    message — and the recommendation flips to a burn.
                  </span>
                </li>
                <li className="flex gap-3">
                  <span className="mt-[7px] h-1.5 w-1.5 shrink-0 rounded-full bg-clay" />
                  <span>
                    <strong>Switch the threshold to 1e-4.</strong> The engine accepts a
                    risk it previously refused — and the panel warns you that τ was
                    tuned at {DEMO_PROFILE_THRESHOLD.toExponential(0)}, so the
                    zero-missed guarantee no longer applies.
                  </span>
                </li>
              </ul>
              <p className="mt-4 border-t border-ink/10 pt-3 text-xs leading-relaxed text-ink/50">
                Every control issues a live call to <span className="font-mono">POST /api/assess</span>.
                There are no cached answers and no demonstration mode: this is the
                same engine and the same cost model the historical replay was scored on.
              </p>
            </Reveal>
          </div>

          {/* Event switcher */}
          {eventIds.length > 0 && (
            <div className="mt-10">
              <p className="label mb-3">switch event</p>
              <div className="flex flex-wrap gap-2">
                {[DEMO_EVENT, QUIET_EVENT, ...eventIds.filter(
                  (id) => id !== DEMO_EVENT && id !== QUIET_EVENT,
                )].slice(0, 14).map((id) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setSelectedId(Number(id))}
                    className={
                      String(id) === String(selectedId) ? 'pill-dark' : 'pill-ghost'
                    }
                  >
                    <span className="font-mono text-xs">{id}</span>
                    {id === DEMO_EVENT && <span className="text-[10px] opacity-70">rising</span>}
                    {id === QUIET_EVENT && <span className="text-[10px] opacity-70">quiet</span>}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Adversarial */}
          <div className="mt-20">
            <AdversarialPanel />
          </div>

          <div className="mt-20">
            <ReplayTheatre />
          </div>

          <div className="mt-20">
            <CalibrationPanel />
          </div>

          <div className="mt-20">
            <AuditPanel />
          </div>

          <div className="mt-16">
            <FleetBoard
              rows={fleet}
              loading={loadingFleet}
              busy={rankingFleet}
              selectedId={selectedId}
              onSelect={(id) => {
                setSelectedId(Number(id))
                demoRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
              }}
            />
          </div>
        </div>
      </section>

      {/* ---------------------------------------------------------------- */}
      <Section id="evidence" className="pt-28">
        <Heading
          eyebrow="the evidence"
          serif="We report the baseline"
          bold="whether it flatters us or not"
          body="Most student projects in this domain quietly omit the comparison. Reporting it is both more honest and, in front of an informed judge, far more credible."
        />
        <EvidencePanel audit={audit} />
      </Section>

      <Footer />
    </div>
  )
}

/* ------------------------------------------------------------------ */

function Nav({ onExplore, health, healthChecked }) {
  return (
    <header className="sticky top-0 z-40 border-b border-ink/[0.06] bg-cream/80 backdrop-blur-md">
      <nav className="mx-auto flex max-w-6xl items-center justify-between px-5 py-4">
        <div className="flex items-center gap-6">
          <a href="#gap" className="hidden text-sm text-ink/60 transition hover:text-ink sm:block">
            The gap
          </a>
          <a href="#demo" className="hidden text-sm text-ink/60 transition hover:text-ink sm:block">
            System
          </a>
        </div>

        <a href="#top" className="font-display text-xl tracking-tight">
          KAVACH
        </a>

        <div className="flex items-center gap-4">
          <a
            href="#evidence"
            className="hidden text-sm text-ink/60 transition hover:text-ink sm:block"
          >
            Evidence
          </a>
          <StatusDot health={health} checked={healthChecked} />
          <button type="button" onClick={onExplore} className="pill-dark !px-4 !py-2">
            <span className="text-xs">Live decision</span>
            <span aria-hidden>→</span>
          </button>
        </div>
      </nav>
    </header>
  )
}

function StatusDot({ health, checked }) {
  const ok = health?.models_loaded
  // Before the check returns this is genuinely unknown; after it returns, a
  // null health means unreachable, not "still loading". Leaving the ellipsis up
  // forever would read as a slow connection rather than an absent backend.
  const state = ok ? 'live' : !checked ? 'checking' : health ? 'offline' : 'no backend'
  return (
    <span className="hidden items-center gap-1.5 md:flex" title={health?.error ?? 'API status'}>
      <span
        className={`inline-block h-1.5 w-1.5 rounded-full ${
          ok ? 'bg-signal' : state === 'checking' ? 'bg-clay' : 'bg-ember'
        }`}
      />
      <span className="label">{state === 'checking' ? '…' : state}</span>
    </span>
  )
}

function Section({ id, children, className = '' }) {
  return (
    <section id={id} className={`px-5 ${className}`}>
      <div className="mx-auto max-w-6xl">{children}</div>
    </section>
  )
}

function Heading({ eyebrow, serif, bold, body }) {
  return (
    <div className="mx-auto max-w-3xl text-center">
      <Reveal as="p" y={0} className="label">
        {eyebrow}
      </Reveal>
      <Reveal as="h2" duration={0.7} className="mt-4 text-balance">
        <span className="block font-display text-4xl italic leading-tight md:text-5xl">
          {serif}
        </span>
        <span className="mt-1 block text-4xl font-bold leading-tight tracking-[-0.02em] md:text-5xl">
          {bold}
        </span>
      </Reveal>
      {body && (
        <Reveal
          as="p"
          y={14}
          delay={0.12}
          duration={0.7}
          className="mx-auto mt-5 max-w-2xl text-[15px] leading-relaxed text-ink/60"
        >
          {body}
        </Reveal>
      )}
    </div>
  )
}

/**
 * Says plainly why nothing below this responds.
 *
 * Two different failures look identical from the sofa and are not the same
 * thing, so they are reported separately: an API that answered and is missing
 * its model, and no API at all -- which is what this page looks like when the
 * static bundle is deployed without a backend. Leaving that unexplained would
 * present empty panels as if they were the product.
 */
function OfflineNotice({ error, unreachable }) {
  return (
    <div className="mt-8 rounded-2xl border border-ember/25 bg-ember/[0.05] px-5 py-5">
      <p className="label text-ember">
        {unreachable ? 'no backend attached to this deployment' : 'API not serving models'}
      </p>
      {unreachable ? (
        <>
          <p className="mt-2 text-sm leading-relaxed text-ink/75">
            <strong>Everything below this line is inert.</strong> The decision
            engine, the message scrubber, the manoeuvre solver, the abstention
            gate, the fleet ranking, the audit log and the historical replay all
            run server-side, and this deployment is the interface only.
          </p>
          <p className="mt-2 text-sm leading-relaxed text-ink/75">
            The API needs the 233 MB ESA corpus and a PyTorch ensemble resident
            to answer one request — 1.65 GB, measured — which does not fit any
            free tier we could reach. Rather than host something that answers
            some of the time, it is not hosted at all.
          </p>
          <p className="mt-3 text-sm leading-relaxed text-ink/75">
            To see it work, clone{' '}
            <a
              className="underline decoration-ink/30 underline-offset-2 hover:decoration-ink"
              href="https://github.com/Arya-Patil686/kavach-hop"
            >
              github.com/Arya-Patil686/kavach-hop
            </a>{' '}
            and run <span className="font-mono text-[13px]">make setup &amp;&amp; make data &amp;&amp; make all</span>,
            then <span className="font-mono text-[13px]">make demo</span>. The
            README states what each step downloads and how long it takes.
          </p>
        </>
      ) : (
        <p className="mt-2 text-sm leading-relaxed text-ink/70">
          The interface is rendering, but no assessments can be produced until the
          backend is running with a trained forecaster.
        </p>
      )}
      {error && (
        <code className="mt-2 block font-mono text-[11px] text-ink/45">{error}</code>
      )}
    </div>
  )
}

function EvidencePanel({ audit }) {
  return (
    <div className="mt-12 grid gap-4 md:grid-cols-3">
      <div className="card p-7 md:col-span-2">
        <p className="label">objective O1 — the honest benchmark</p>
        <h3 className="mt-2 font-display text-2xl">
          ESA&rsquo;s Latest-Risk-Prediction baseline, reproduced
        </h3>
        <p className="mt-3 text-sm leading-relaxed text-ink/65">
          Pooled over every labelled event in the corpus, ESA&rsquo;s one-line baseline
          scores <span className="font-mono">24.71</span>. Trying harder with a classical
          trend extrapolation makes it <em>worse</em> (<span className="font-mono">28.81</span>)
          — the same finding ESA published, reproduced independently before we built
          anything else.
        </p>
        <p className="mt-3 text-xs leading-relaxed text-ink/50">
          Scored on an event-level split of the labelled training corpus. ESA&rsquo;s
          official test file is truncated at two days to closest approach and carries no
          final-CDM risk, so it cannot be scored offline. We say so rather than quietly
          scoring on a file that cannot be scored.
        </p>
      </div>

      <div className="card p-7">
        <p className="label">layer E — audit</p>
        <h3 className="mt-2 font-display text-2xl">Tamper-evident log</h3>
        {audit ? (
          <>
            <div className="mt-4 space-y-2 font-mono text-xs">
              <Row label="records" value={audit.n_records} />
              <Row label="chain valid" value={audit.valid ? 'yes' : 'no'} />
            </div>
            <p className="mt-3 break-all font-mono text-[10px] text-ink/40">
              root {audit.merkle_root?.slice(0, 32)}…
            </p>
          </>
        ) : (
          <p className="mt-4 text-sm text-ink/55">
            Every recommendation is appended to a hash chain. Editing any earlier record
            invalidates every hash after it.
          </p>
        )}
      </div>
    </div>
  )
}

function Row({ label, value }) {
  return (
    <div className="flex items-baseline justify-between border-b border-ink/[0.07] pb-1.5">
      <span className="label">{label}</span>
      <span>{value}</span>
    </div>
  )
}

function Footer() {
  return (
    <footer className="mt-28 border-t border-ink/10 px-5 py-12">
      <div className="mx-auto flex max-w-6xl flex-col justify-between gap-6 md:flex-row">
        <div>
          <p className="font-display text-2xl">KAVACH</p>
          <p className="mt-2 max-w-md text-sm leading-relaxed text-ink/55">
            The flight dynamics team that every small satellite deserves, and almost
            none can afford. Built on public data, self-hostable, offline-capable.
          </p>
        </div>
        <div className="text-sm text-ink/50">
          <p>Team bugs janta party</p>
          <p className="mt-1">Hackers Occupied Pune · Vishwakarma Institute of Technology</p>
          <p className="mt-1">ESA Kelvins corpus · Celestrak GP catalogue</p>
        </div>
      </div>
    </footer>
  )
}
