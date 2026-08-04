import { motion } from 'framer-motion'
import { useCallback, useEffect, useState } from 'react'
import { api } from '../lib/api'
import Reveal from './Reveal'

/**
 * Layer E, watched rather than asserted.
 *
 * A tamper-evident log makes two separate claims, and only one of them is
 * usually demonstrated. The first is that nobody edited the record — a hash
 * chain proves that, and the "verify" button proves the hash chain. The second
 * is that the record was *true when it was written*, and a chain says nothing
 * about it: a system that sealed a fabricated answer would verify perfectly.
 *
 * This panel closes the second gap by re-executing a sealed decision. Each
 * record carries the inputs it was produced from, so the engine can be run
 * again and the result hashed under the original index, timestamp and
 * predecessor. Matching hashes mean the sealed answer is the answer those
 * inputs actually produce — a much stronger statement than "unedited".
 *
 * That check only became possible once inference was made deterministic.
 * While Monte Carlo dropout drew from the global RNG, re-execution returned a
 * marginally different probability every time and no hash would ever have
 * matched.
 */
export default function AuditPanel({ className = '' }) {
  const [records, setRecords] = useState([])
  const [verification, setVerification] = useState(null)
  const [selected, setSelected] = useState(null)
  const [replay, setReplay] = useState(null)
  const [drill, setDrill] = useState(null)
  const [busy, setBusy] = useState(null)

  const refresh = useCallback(async () => {
    const [payload, verified] = await Promise.all([
      api.auditRecords(40),
      api.verifyAudit(),
    ])
    setRecords(payload?.records ?? [])
    setVerification(verified)
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  const reexecute = async (index) => {
    setBusy('replay')
    setSelected(index)
    setReplay(null)
    const result = await api.reexecuteRecord(index)
    setReplay(result)
    setBusy(null)
  }

  const tamper = async (index) => {
    setBusy('tamper')
    setDrill(null)
    const result = await api.tamperDrill(index, 'action')
    setDrill(result)
    setBusy(null)
  }

  const empty = records.length === 0

  return (
    <Reveal y={20} className={className}>
      <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="label">layer E · tamper-evident audit</p>
          <h3 className="mt-1 font-display text-3xl">Prove it, live</h3>
        </div>
        <p className="max-w-md text-xs leading-relaxed text-ink/55">
          A hash chain proves nobody edited the log. It cannot prove the log was
          ever true. Re-execute a sealed decision and watch the engine reproduce
          its hash exactly — then break one and watch the chain notice.
        </p>
      </div>

      <div className="grid gap-4 lg:grid-cols-5">
        {/* Chain state + record list */}
        <div className="card overflow-hidden lg:col-span-2">
          <div
            className={`flex items-center justify-between px-5 py-3 ${
              verification?.valid ? 'bg-signal/[0.06]' : 'bg-ember/[0.06]'
            }`}
          >
            <span className="label">chain state</span>
            <span
              className={`font-mono text-xs ${
                verification?.valid ? 'text-signal' : 'text-ember'
              }`}
            >
              {verification == null
                ? '…'
                : verification.valid
                  ? `intact · ${verification.n_records} records`
                  : 'BROKEN'}
            </span>
          </div>

          <div className="max-h-[22rem] overflow-y-auto">
            {empty && (
              <p className="px-5 py-6 text-sm leading-relaxed text-ink/55">
                No decisions sealed yet. Assess an event above and it will be
                appended here — the log is written by the same engine call the
                decision card renders, not by this panel.
              </p>
            )}
            {records.map((record) => (
              <button
                key={record.index}
                type="button"
                onClick={() => reexecute(record.index)}
                className={`flex w-full items-center gap-3 border-b border-ink/[0.06] px-5 py-3 text-left transition-colors hover:bg-ink/[0.03] ${
                  selected === record.index ? 'bg-ink/[0.05]' : ''
                }`}
              >
                <span className="font-mono text-[10px] text-ink/40">
                  #{record.index}
                </span>
                <span className="flex-1">
                  <span className="block font-mono text-xs">
                    event {record.event_id}
                  </span>
                  <span className="block font-mono text-[10px] text-ink/45">
                    {record.record_hash.slice(0, 20)}…
                  </span>
                </span>
                <Verdict action={record.action} />
              </button>
            ))}
          </div>

          {verification?.merkle_root && (
            <div className="border-t border-ink/10 px-5 py-3">
              <p className="label">merkle root</p>
              <p className="mt-1 break-all font-mono text-[10px] leading-relaxed text-ink/55">
                {verification.merkle_root}
              </p>
            </div>
          )}
        </div>

        {/* Re-execution */}
        <div className="lg:col-span-3">
          <motion.div layout className="card overflow-hidden">
            <motion.div
              layout
              className={`h-1 w-full ${
                replay == null
                  ? 'bg-ink/15'
                  : replay.reproduced
                    ? 'bg-signal'
                    : 'bg-ember'
              }`}
            />
            <div className="p-6">
              <p className="label">re-execution</p>
              {/* Keyed remount rather than AnimatePresence mode="wait": the
                  wait-for-exit handshake strands the headline a step behind
                  when a judge clicks through records quickly. */}
              <motion.h4
                key={replay == null ? `idle-${busy}` : `done-${replay.index}`}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.25 }}
                className="mt-1 font-display text-2xl leading-tight"
              >
                {busy === 'replay'
                  ? 'Re-running the engine…'
                  : replay == null
                    ? 'Select a sealed record'
                    : replay.reproduced
                      ? 'Reproduced exactly'
                      : 'DID NOT REPRODUCE'}
              </motion.h4>

              {replay && (
                <>
                  <div className="mt-5 space-y-2">
                    <HashRow label="sealed at write time" value={replay.sealed_hash} />
                    <HashRow
                      label="recomputed just now"
                      value={replay.recomputed_hash}
                      tone={replay.reproduced ? 'text-signal' : 'text-ember'}
                    />
                  </div>

                  <div className="mt-5 grid grid-cols-2 gap-4 border-t border-ink/10 pt-4 sm:grid-cols-4">
                    <Stat label="action" value={replay.recomputed_action} />
                    <Stat
                      label="probability"
                      value={replay.recomputed_collision_probability.toExponential(2)}
                    />
                    <Stat label="messages" value={replay.n_messages} />
                    <Stat label="τ" value={replay.chance_constraint_tau} />
                  </div>

                  <p className="mt-4 text-xs leading-relaxed text-ink/55">
                    {replay.reproduced
                      ? 'The record carries the inputs it was made from, so the engine ran again on exactly those inputs and the result hashed to the same value that was sealed. This is only possible because inference is deterministic — the dropout RNG is seeded per prediction rather than drawn from the global stream.'
                      : 'The sealed answer is not the answer these inputs now produce. Either the model changed or the record is not what it claims to be.'}
                  </p>
                </>
              )}
            </div>
          </motion.div>

          {/* Tamper drill */}
          <motion.div layout className="card mt-4 overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-ink/[0.07] px-6 py-4">
              <div>
                <p className="label">tamper drill</p>
                <p className="mt-1 text-xs leading-relaxed text-ink/55">
                  Rewrites one record&rsquo;s verdict in a detached copy. The
                  live log is never touched.
                </p>
              </div>
              <button
                type="button"
                disabled={empty || busy === 'tamper'}
                onClick={() => tamper(selected ?? 0)}
                className="pill-dark !px-4 !py-2 !text-xs transition-transform hover:scale-[1.03] active:scale-[0.98] disabled:opacity-40"
              >
                {busy === 'tamper' ? 'editing…' : `Falsify record #${selected ?? 0}`}
              </button>
            </div>

            {drill && (
              <motion.div
                key={`${drill.index}-${drill.edit}`}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.3 }}
                className="bg-ember/[0.05] p-6"
              >
                <p className="font-mono text-xs text-ink/70">{drill.edit}</p>

                <div className="mt-4 flex items-center gap-3">
                  <Pill ok>chain valid before</Pill>
                  <span className="text-ink/30">→</span>
                  <Pill ok={drill.chain_valid_after_edit}>
                    {drill.chain_valid_after_edit ? 'still valid' : 'chain broken'}
                  </Pill>
                </div>

                <div className="mt-5 space-y-2">
                  <HashRow label="root over sealed hashes" value={drill.merkle_root_sealed} />
                  <HashRow
                    label="root rebuilt from content"
                    value={drill.merkle_root_from_content}
                    tone="text-ember"
                  />
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-ink/50">
                  The sealed root does not move — the forger edited the content,
                  not the hash beside it. That is exactly why quoting a stored
                  root proves nothing on its own. Rebuilding the tree from what
                  the records now <em>say</em> is what diverges.
                </p>

                <div className="mt-5 border-t border-ink/10 pt-3">
                  <p className="label">what verification reports</p>
                  <ul className="mt-2 space-y-2">
                    {drill.problems.map((problem) => (
                      <li
                        key={problem}
                        className="flex gap-2 font-mono text-[11px] leading-relaxed text-ink/75"
                      >
                        <span className="mt-[6px] inline-block h-1.5 w-1.5 shrink-0 rounded-full bg-ember" />
                        {problem}
                      </li>
                    ))}
                  </ul>
                </div>

                {drill.live_log_untouched && (
                  <p className="mt-4 font-mono text-[11px] text-signal">
                    live log re-verified after the drill: intact
                  </p>
                )}
              </motion.div>
            )}
          </motion.div>
        </div>
      </div>
    </Reveal>
  )
}

function HashRow({ label, value, tone = 'text-ink/70' }) {
  return (
    <div>
      <p className="label">{label}</p>
      <p className={`mt-0.5 break-all font-mono text-[11px] leading-relaxed ${tone}`}>
        {value}
      </p>
    </div>
  )
}

function Stat({ label, value }) {
  return (
    <div>
      <p className="label">{label}</p>
      <p className="mt-0.5 font-mono text-xs">{value}</p>
    </div>
  )
}

function Pill({ ok, children }) {
  return (
    <span
      className={`rounded-full px-3 py-1 font-mono text-[11px] ${
        ok ? 'bg-signal/15 text-signal' : 'bg-ember/15 text-ember'
      }`}
    >
      {children}
    </span>
  )
}

function Verdict({ action }) {
  const tone =
    action === 'manoeuvre'
      ? 'bg-ember/15 text-ember'
      : action === 'escalate'
        ? 'bg-clay/20 text-clay'
        : 'bg-moss/15 text-moss'
  return (
    <span className={`rounded-full px-2 py-0.5 text-[10px] uppercase tracking-wide ${tone}`}>
      {action}
    </span>
  )
}
