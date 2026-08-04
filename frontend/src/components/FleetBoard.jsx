import { motion } from 'framer-motion'
import { useMemo, useState } from 'react'
import Reveal from './Reveal'
import { formatHours } from '../lib/api'

const ACTION_TONE = {
  wait: 'text-moss border-moss/25 bg-moss/[0.07]',
  manoeuvre: 'text-ember border-ember/25 bg-ember/[0.07]',
  escalate: 'text-ink/70 border-clay bg-clay/[0.15]',
}

/**
 * The fleet triage board, re-ranked live.
 *
 * Rows are ordered by **expected cost**, not by raw collision probability.
 * That ordering is the operational contribution: probability alone cannot tell
 * an analyst which of two hundred alerts to open first, because a moderate
 * probability against a nearly-dry propellant budget six hours from its
 * deadline outranks a higher probability that can still be handled next week.
 *
 * Asserting that is cheap. So the board lets the ordering be switched, and
 * animates the rows between the two — the distance a row travels is how much
 * expected cost disagrees with probability about it. A static table ranked by
 * a column the viewer cannot re-sort proves nothing; the reordering is the
 * argument. The ranking also re-runs whenever the operator profile changes,
 * because expected cost depends on the spacecraft and probability does not.
 */
export default function FleetBoard({
  rows,
  loading,
  onSelect,
  selectedId,
  busy,
  className = '',
}) {
  const [orderBy, setOrderBy] = useState('cost')

  // Both orderings, plus how far each row moves between them.
  const { ordered, movement } = useMemo(() => {
    if (!rows?.length) return { ordered: [], movement: new Map() }

    const byCost = [...rows].sort((a, b) => b.expected_cost - a.expected_cost)
    const byProbability = [...rows].sort(
      (a, b) => b.collision_probability - a.collision_probability,
    )

    const costRank = new Map(byCost.map((r, i) => [r.event_id, i]))
    const probabilityRank = new Map(byProbability.map((r, i) => [r.event_id, i]))
    const delta = new Map(
      rows.map((r) => [
        r.event_id,
        probabilityRank.get(r.event_id) - costRank.get(r.event_id),
      ]),
    )

    return {
      ordered: orderBy === 'cost' ? byCost : byProbability,
      movement: delta,
    }
  }, [rows, orderBy])

  const disagreements = [...movement.values()].filter((d) => d !== 0).length

  return (
    <div className={className}>
      <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="label">fleet triage</p>
          <h3 className="mt-1 font-display text-3xl">
            {orderBy === 'cost' ? 'Ranked by expected cost' : 'Ranked by probability'}
          </h3>
        </div>
        <div className="flex flex-col items-end gap-2">
          <div className="flex gap-2">
            {[
              ['cost', 'expected cost'],
              ['probability', 'probability'],
            ].map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setOrderBy(key)}
                className={
                  orderBy === key
                    ? 'pill-dark !px-3 !py-1.5 !text-xs'
                    : 'pill-ghost !px-3 !py-1.5 !text-xs transition-transform hover:scale-[1.04]'
                }
              >
                {label}
              </button>
            ))}
          </div>
          <p className="max-w-sm text-right text-xs leading-relaxed text-ink/55">
            {disagreements > 0 ? (
              <>
                Switch the ordering and watch{' '}
                <strong>{disagreements} of {movement.size} rows move.</strong>{' '}
                Expected cost folds in what the asset is worth and whether
                anything can still be done; probability knows none of that.
              </>
            ) : (
              'Expected cost folds together how likely the event is, what the asset is worth, and whether anything can still be done about it.'
            )}
          </p>
        </div>
      </div>

      <div className="overflow-hidden rounded-3xl border border-ink/[0.07] bg-white/40">
        <div className="hidden grid-cols-12 gap-3 border-b border-ink/[0.07] px-5 py-3 md:grid">
          <span className="label col-span-1">event</span>
          <span className="label col-span-2">secondary</span>
          <span className="label col-span-2">expected cost</span>
          <span className="label col-span-2">probability</span>
          <span className="label col-span-2">deadline</span>
          <span className="label col-span-3">recommendation</span>
        </div>

        {loading && (
          <div className="px-5 py-10 text-center">
            <span className="label">screening events…</span>
          </div>
        )}

        {!loading && ordered.length === 0 && (
          <div className="px-5 py-10 text-center">
            <span className="label">no events — start the API to populate the board</span>
          </div>
        )}

        <motion.div layout className={busy ? 'opacity-60 transition-opacity' : ''}>
          {ordered.map((row, index) => {
            const selected = String(row.event_id) === String(selectedId)
            const moved = movement.get(row.event_id) ?? 0
            return (
              <motion.button
                layout
                key={row.event_id}
                type="button"
                onClick={() => onSelect?.(row.event_id)}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{
                  layout: { duration: 0.55, ease: [0.22, 1, 0.36, 1] },
                  duration: 0.4,
                  delay: Math.min(index * 0.03, 0.3),
                }}
                whileHover={{ backgroundColor: 'rgba(20,18,16,0.035)' }}
                className={`grid w-full grid-cols-2 gap-3 border-b border-ink/[0.05] px-5 py-4 text-left last:border-0 md:grid-cols-12 ${
                  selected ? 'bg-ink/[0.05]' : ''
                }`}
              >
                <span className="col-span-1 flex items-center gap-1.5 font-mono text-sm">
                  {selected && <span className="text-ember">▸</span>}
                  {row.event_id}
                </span>
                <span className="col-span-2 truncate text-sm text-ink/70">
                  {row.secondary_name}
                </span>
                <span className="col-span-2 flex items-baseline gap-2 font-mono text-sm">
                  {row.expected_cost.toExponential(1)}
                  {moved !== 0 && (
                    <span
                      className={`text-[10px] ${moved > 0 ? 'text-ember' : 'text-moss'}`}
                      title={
                        moved > 0
                          ? `${moved} place${Math.abs(moved) > 1 ? 's' : ''} more urgent than probability alone suggests`
                          : `${-moved} place${Math.abs(moved) > 1 ? 's' : ''} less urgent than probability alone suggests`
                      }
                    >
                      {moved > 0 ? `▲${moved}` : `▼${-moved}`}
                    </span>
                  )}
                </span>
                <span className="col-span-2 font-mono text-sm text-ink/70">
                  {row.collision_probability.toExponential(1)}
                </span>
                <span
                  className={`col-span-2 font-mono text-sm ${
                    row.hours_until_deadline < 24 ? 'text-ember' : 'text-ink/70'
                  }`}
                >
                  {formatHours(row.hours_until_deadline)}
                </span>
                <span className="col-span-3 flex items-center gap-2">
                  <span
                    className={`rounded-full border px-2.5 py-1 font-mono text-[10px] uppercase tracking-widest ${
                      ACTION_TONE[row.recommendation] ?? ACTION_TONE.wait
                    }`}
                  >
                    {row.recommendation}
                  </span>
                  {row.confidence === 'low' && (
                    <span className="label text-ember">low confidence</span>
                  )}
                </span>
              </motion.button>
            )
          })}
        </motion.div>
      </div>

      {ordered.length > 0 && (
        <Reveal y={10} delay={0.1}>
          <p className="mt-3 text-xs leading-relaxed text-ink/50">
            Ranked live under the profile set in Mission Control — change the
            propellant budget or the threshold and the order recomputes, because
            expected cost depends on the spacecraft. Click any row to load that
            event above.
          </p>
        </Reveal>
      )}
    </div>
  )
}
