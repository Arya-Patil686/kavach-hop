import { motion, useScroll, useTransform } from 'framer-motion'
import { useRef } from 'react'

/**
 * The landing hero.
 *
 * Opens on the negative result, deliberately. ESA already ran a global
 * competition on this exact dataset and 85 of 97 teams failed to beat a
 * one-line baseline. Leading with the strongest argument against the obvious
 * version of our own idea establishes in fifteen seconds that we know the
 * field, and everything afterwards is heard differently.
 */

const ARC_CARDS = [
  { title: 'Screening', line: '16,108 objects propagated', tone: 'bg-[#3E4A38]' },
  { title: 'Forecast', line: 'distribution, not a point', tone: 'bg-[#6C5B4B]' },
  { title: 'Decide', line: 'wait or burn — with a deadline', tone: 'bg-[#C4462F]' },
  { title: 'Solve', line: 'verified executable burn', tone: 'bg-[#5A6B4B]' },
  { title: 'Audit', line: 'hash-chained decision log', tone: 'bg-[#8A7A63]' },
]

export default function Hero({ onExplore }) {
  const ref = useRef(null)
  const { scrollYProgress } = useScroll({ target: ref, offset: ['start start', 'end start'] })
  const arcY = useTransform(scrollYProgress, [0, 1], [0, -90])
  const arcOpacity = useTransform(scrollYProgress, [0, 0.8], [1, 0])

  return (
    <section ref={ref} className="relative px-5 pt-14 md:pt-20">
      <div className="mx-auto max-w-5xl text-center">
        <motion.p
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
          className="label"
        >
          HACKERS OCCUPIED PUNE · VISHWAKARMA INSTITUTE OF TECHNOLOGY · TEAM BUGS JANTA PARTY
        </motion.p>

        <h1 className="mt-6 text-balance">
          <motion.span
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1], delay: 0.05 }}
            className="block font-display text-[2.6rem] italic leading-[1.05] tracking-tight md:text-6xl"
          >
            Everyone else predicts the risk.
          </motion.span>
          <motion.span
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1], delay: 0.18 }}
            className="mt-1 block text-[2.4rem] font-bold leading-[1.05] tracking-[-0.03em] md:text-[4.2rem]"
          >
            We answer whether to burn.
          </motion.span>
        </h1>

        <motion.p
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, delay: 0.3 }}
          className="mx-auto mt-6 max-w-xl text-[15px] leading-relaxed text-ink/60"
        >
          A conjunction message tells a satellite operator that something might hit
          them. It does not tell them what to do about it. KAVACH does — burn this
          much, in this direction, at this epoch, or wait, and here is exactly when
          waiting stops being safe.
        </motion.p>

        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, delay: 0.42 }}
          className="mt-8 flex flex-wrap items-center justify-center gap-3"
        >
          <button type="button" onClick={onExplore} className="pill-dark">
            See a live decision
            <span aria-hidden>→</span>
          </button>
          <a href="#evidence" className="pill-ghost">
            The evidence
          </a>
        </motion.div>
      </div>

      {/* The perspective arc of pipeline cards */}
      <motion.div
        style={{ y: arcY, opacity: arcOpacity }}
        className="mx-auto mt-16 flex max-w-6xl items-end justify-center gap-3 md:gap-4"
      >
        {ARC_CARDS.map((card, index) => {
          const middle = (ARC_CARDS.length - 1) / 2
          const offset = index - middle
          const rotate = offset * 7
          const lift = Math.abs(offset) * 26
          return (
            <motion.div
              key={card.title}
              initial={{ opacity: 0, y: 60, rotateY: rotate * 2 }}
              animate={{ opacity: 1, y: lift, rotateY: rotate }}
              transition={{
                duration: 0.9,
                delay: 0.5 + index * 0.09,
                ease: [0.22, 1, 0.36, 1],
              }}
              whileHover={{ y: lift - 14, rotateY: 0, transition: { duration: 0.35 } }}
              style={{ transformPerspective: 1200 }}
              className={`relative flex h-40 w-24 shrink-0 flex-col justify-end overflow-hidden rounded-2xl p-3 text-left shadow-[0_18px_40px_-24px_rgba(20,18,16,0.55)] md:h-56 md:w-36 md:p-4 ${card.tone}`}
            >
              <span className="font-mono text-[9px] uppercase tracking-[0.16em] text-white/55">
                0{index + 1}
              </span>
              <span className="mt-1 text-sm font-semibold leading-tight text-white md:text-base">
                {card.title}
              </span>
              <span className="mt-1 text-[10px] leading-snug text-white/65 md:text-[11px]">
                {card.line}
              </span>
            </motion.div>
          )
        })}
      </motion.div>

      {/* The negative result, stated up front */}
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.8, delay: 1.1 }}
        className="mx-auto mt-14 max-w-3xl border-t border-ink/10 pt-8 text-center"
      >
        <p className="text-[15px] leading-relaxed text-ink/70">
          In 2019 ESA ran a public machine-learning competition on this exact dataset.
          Ninety-seven teams tried to forecast collision risk better than a baseline
          that simply repeats the most recent value.{' '}
          <span className="font-semibold text-ink">Twelve succeeded.</span> We reproduced
          that baseline ourselves before writing another line of code, and we report
          every number against it — favourably or otherwise.
        </p>
      </motion.div>
    </section>
  )
}
