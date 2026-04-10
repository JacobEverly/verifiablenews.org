'use client'
import { motion } from 'motion/react'
import type { ReactNode } from 'react'

const ease = [0.16, 1, 0.3, 1] as const

const sectionVariants = {
  hidden: { opacity: 0, y: 24 },
  show: {
    opacity: 1,
    y: 0,
    transition: { duration: 0.5, ease },
  },
}

const staggerContainer = {
  hidden: {},
  show: {
    transition: { staggerChildren: 0.06 },
  },
}

const staggerItem = {
  hidden: { opacity: 0, y: 20 },
  show: {
    opacity: 1,
    y: 0,
    transition: { duration: 0.45, ease },
  },
}

export function AnimatedSection({
  children,
  className,
  id,
  animateOnMount = false,
}: {
  children: ReactNode
  className?: string
  id?: string
  animateOnMount?: boolean
}) {
  return (
    <motion.section
      id={id}
      className={className}
      variants={sectionVariants}
      {...(animateOnMount
        ? { initial: 'hidden', animate: 'show' }
        : { initial: 'hidden', whileInView: 'show', viewport: { once: true, margin: '-80px' } }
      )}
    >
      {children}
    </motion.section>
  )
}

export function StaggerContainer({
  children,
  className,
  animateOnMount = false,
}: {
  children: ReactNode
  className?: string
  animateOnMount?: boolean
}) {
  return (
    <motion.div
      className={className}
      variants={staggerContainer}
      {...(animateOnMount
        ? { initial: 'hidden', animate: 'show' }
        : { initial: 'hidden', whileInView: 'show', viewport: { once: true, margin: '-80px' } }
      )}
    >
      {children}
    </motion.div>
  )
}

export function StaggerItem({
  children,
  className,
}: {
  children: ReactNode
  className?: string
}) {
  return (
    <motion.div className={className} variants={staggerItem}>
      {children}
    </motion.div>
  )
}
