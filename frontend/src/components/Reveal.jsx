import { motion, useReducedMotion } from 'framer-motion'
import { useEffect, useRef, useState } from 'react'

/**
 * A scroll reveal that cannot leave content invisible.
 *
 * Framer Motion's `whileInView` animates from `opacity: 0` and relies on an
 * IntersectionObserver to animate back to 1. If that observer never fires --
 * which happens when the page is scrolled programmatically, when an anchor
 * link jumps straight into a section, when the element is already in view on
 * mount, or when the viewport reports a zero height inside an embedded browser
 * -- the element stays at `opacity: 0` forever and the section renders blank.
 *
 * That is a bad trade for a decorative animation: the failure mode of a fancy
 * entrance should be "no animation", never "no content". This component keeps
 * the reveal but arms a timer alongside it, so the content becomes visible
 * regardless of whether the observer ever fired.
 *
 * It also honours `prefers-reduced-motion` by rendering statically.
 */
export default function Reveal({
  children,
  y = 18,
  delay = 0,
  duration = 0.6,
  className = '',
  as = 'div',
  ...rest
}) {
  const [visible, setVisible] = useState(false)
  const reduceMotion = useReducedMotion()
  const timer = useRef(null)

  useEffect(() => {
    // Safety net. Long enough that the observer normally wins and the reveal
    // looks intentional; short enough that nobody sees an empty section.
    timer.current = setTimeout(() => setVisible(true), 900 + delay * 1000)
    return () => clearTimeout(timer.current)
  }, [delay])

  if (reduceMotion) {
    const Tag = as
    return (
      <Tag className={className} {...rest}>
        {children}
      </Tag>
    )
  }

  const MotionTag = motion[as] ?? motion.div

  return (
    <MotionTag
      className={className}
      initial={{ opacity: 0, y }}
      animate={visible ? { opacity: 1, y: 0 } : undefined}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.05 }}
      transition={{ duration, delay, ease: [0.22, 1, 0.36, 1] }}
      onViewportEnter={() => setVisible(true)}
      {...rest}
    >
      {children}
    </MotionTag>
  )
}
