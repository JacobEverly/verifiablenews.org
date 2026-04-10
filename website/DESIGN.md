# Prediction Market Settlement Demo — Design System

Extends `~/.claude/design-library/boundless-base.md`.

## Purpose

Operator pitch page. The audience is prediction-market ops teams (Polymarket, Kalshi). They are skeptical, data-literate, and will scroll fast. Every section must earn attention with substance, not decoration.

## Personality Layer

**Tone:** Confident but honest. Claims are narrow and backed by numbers. Misses are shown alongside wins. The page sells credibility, not hype.

**Display font:** Inter (same as body — no personality split needed for a data-heavy pitch)

**Accent:** Sage green from the Everforest palette (`sage-500: #8da86e`). Used sparingly — stat highlights, matched-outcome badges, the CTA block. Everything else is neutral zinc.

## Color Tokens

Inherits `surface-*` and `sage-*` from tailwind.config.ts (Everforest-inspired warm palette).

- Light bg: `surface-50` (#faf8f5) — warm white, not cold
- Card surface: transparent or `surface-50` with subtle `bg-surface-100/50` for grouped panels
- Positive tone: `sage-50/70` bg + `sage-700` text
- Negative tone: `red-50/70` bg + `red-700` text
- Neutral muted: `zinc-100` bg

## Layout

- Max content width: `max-w-5xl` (1024px) — narrower than base (1100px) for readability of dense content
- Section gap: `mt-16` (64px) — tighter than base (80-120px) because sections are data-rich
- Card grid gap: `gap-4` (16px) — dense, operator-dashboard feel

### Section Structure
1. Hero — asymmetric split (text 60% / stats 40%)
2. Why now — 3-column narrative cards
3. Benchmark — asymmetric split (evidence lift 45% / leaderboard 55%)
4. Data provenance — 3-column explainer
5. Market explorer — 2-column case study cards
6. V1 product shape — 5-column workflow steps
7. Pilot shape — asymmetric split (scope 48% / integration 52%)
8. Operator FAQ — 2-column Q&A cards
9. Methodology honesty — full-width callout
10. CTA — centered, sage-tinted

## Design Exceptions (vs. Base Theme)

**Card borders are used.** The base theme says "no borders." This page is data-dense with 10+ sections of metric cards, tables, case studies, and workflow steps. Pure background-color differentiation doesn't provide enough visual separation at this density. Borders are hairline (`border-zinc-200 dark:border-zinc-800/50`) and serve a functional role — they delineate data regions, not decorate.

**Equal column grids.** The 3-col narrative cards and 5-col workflow are equal-width. These are brief, parallel items — asymmetry would add visual noise without information value.

## Components

### Stat Card
Hairline border, zinc surface, uppercase label, large value, muted detail text.

### Market Case Card
Status badge (sage for match, red for miss), market type tag, volume, expandable evidence details.

### Metric Panel
Compact panel for Track A/B numbers. Positive = sage bg, muted = zinc bg.

### Workflow Card
Numbered circle (sage), title, body. 5-across on desktop, stacked on mobile.

### FAQ Item
Question as h3, answer as body text. No accordion — all visible. Dense layout.

## Motion Style

**Conservative.** This is a credibility artifact, not a marketing spectacle. Animations should feel like content revealing, not performing.

- Section entrances: fade-up 24px, 500ms, expo-out
- Stagger: 60ms between sibling cards
- Hero: staggered parallel reveal (text column + stats column)
- No GSAP scroll-triggered sequences — Motion `whileInView` is sufficient
- No ambient backgrounds or particle effects

## Copy Voice

- Lead with the operator's problem, not our technology
- Numbers before narrative
- Short paragraphs — max 3 sentences
- Honest about what doesn't work yet
- No buzzwords: "trustless", "revolutionary", "game-changing", "Web3"

## Hard Rules

- All benchmark numbers must match eval/ results exactly
- Model names, costs, and StdIn sizes are placeholders until testing concludes
- Include at least one honest miss in the market explorer
- The methodology section must appear — never hide limitations
- CTA must exist — interested operators need a next step
