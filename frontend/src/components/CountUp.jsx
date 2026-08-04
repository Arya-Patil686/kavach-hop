import { useInView, useReducedMotion } from 'framer-motion'
import { useEffect, useRef, useState } from 'react'

/**
 * A number that counts up when it scrolls into view.
 *
 * Built on the same principle as Reveal: the animation must never be able to
 * hide the content. The displayed value starts at the *final* value and is
 * only replaced by the animated one once the animation actually begins, so if
 * the observer never fires, or the tab is backgrounded, or reduced motion is
 * set, what remains on screen is the real figure rather than a zero or a
 * blank. An entrance effect that can strand a dashboard showing "0 missed
 * events" would be worse than no effect at all.
 */
export default function CountUp({
  value,
  decimals = 0,
  duration = 1.1,
  format,
  className = '',
  prefix = '',
  suffix = '',
}) {
  const ref = useRef(null)
  const inView = useInView(ref, { once: true, amount: 0.4 })
  const reduceMotion = useReducedMotion()
  const [shown, setShown] = useState(value)
  const frame = useRef(null)

  useEffect(() => {
    if (reduceMotion || !inView || !Number.isFinite(value)) {
      setShown(value)
      return undefined
    }

    const start = performance.now()
    const from = 0
    // Ease-out cubic: fast to begin, settling on the true value rather than
    // creeping, so the final figure is legible early and the motion reads as
    // arrival rather than as a slot machine.
    const ease = (t) => 1 - (1 - t) ** 3

    const tick = (now) => {
      const t = Math.min((now - start) / (duration * 1000), 1)
      setShown(from + (value - from) * ease(t))
      if (t < 1) frame.current = requestAnimationFrame(tick)
      else setShown(value)
    }
    frame.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame.current)
  }, [inView, value, duration, reduceMotion])

  const text = format
    ? format(shown)
    : Number(shown).toLocaleString(undefined, {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
      })

  return (
    <span ref={ref} className={className}>
      {prefix}
      {text}
      {suffix}
    </span>
  )
}
