# 2026-02-18

## Session 10:39

### Goal
Redesign the Verifiable Inference website frontend with light/dark theme support, visual alignment fixes, typographic improvements, and branding updates, with all changes committed atomically to a feature branch and pushed to an open PR.

### What we did
- Installed `next-themes`, created `ThemeProvider` and `ThemeToggle` components, enabled Tailwind `darkMode: "class"`, defaulted to system theme
- Added `dark:` variants to all components: Header, Footer, ArticleCard, ProofBadge, ProofPanel, about page, article detail page, globals.css
- Removed duplicate "Verifiable AI News" `<h1>` from homepage hero (header already shows it)
- Renamed site to "Verifiable News" across all metadata, header, and page titles
- Renamed "Summaries" nav link to "Feed"
- Replaced GitHub text link with GitHub SVG icon in header nav; grouped with ThemeToggle at `gap-1`
- Removed card box styling from `ArticleCard` (replaced with bottom border separator); moved hero text into the feed column; reduced top padding
- Footer: fixed Boundless link to `boundless.network`, replaced GitHub text with icon, removed redundant About link
- Typography audit against Practical Typography guidelines:
  - Tightened line heights from 170–175% → 140% (`leading-[1.4]`) across all prose
  - Added `font-kerning: normal` to body in globals.css
  - Fixed uppercase label letterspacing: `tracking-wide` (2.5%) → `tracking-wider` (5%) on source labels and article detail
  - Removed spurious `tracking-wide` from non-uppercase nav links
  - Replaced straight apostrophes (`&apos;`) with curly apostrophes (`'`) in about page
  - Replaced double-hyphen dashes (` -- `) with proper en dashes (`–`) in prose content
- Rebuilt all changes as 11 atomic commits using staged intermediate file states (full reset-and-replay approach), pushed with `--force-with-lease`
- Updated PR description twice to reflect all changes

### Learnings
- Atomic commits across interleaved changes require a reset-and-replay strategy: save final file states, reset, rebuild files incrementally per logical group, commit, then copy in the next diff. `git add -p` alone is error-prone when many changes live in the same hunk.
- `next-themes` requires `suppressHydrationWarning` on `<html>` and a mounted-check in the toggle component to avoid SSR hydration mismatch.
- Tailwind's `tracking-wide` is 0.025em (2.5%) — below the 5–12% minimum recommended for all-caps labels. `tracking-wider` (0.05em) is the correct choice.
- Python `replace` approach for en-dash substitution is more reliable than `sed` with multi-byte Unicode on macOS.

### Skills created/updated
None.

### Files changed
- `website/package.json` / `package-lock.json` — added next-themes
- `website/tailwind.config.ts` — added `darkMode: "class"`
- `website/src/app/globals.css` — body light/dark colors, font-kerning
- `website/src/app/layout.tsx` — ThemeProvider, suppressHydrationWarning, metadata rename
- `website/src/app/page.tsx` — removed h1, hero moved into feed column, reduced padding
- `website/src/app/about/page.tsx` — dark: variants, rename, curly quotes, en dashes
- `website/src/app/articles/[id]/page.tsx` — dark: variants, rename, uppercase tracking, en dashes
- `website/src/components/ThemeProvider.tsx` — new
- `website/src/components/ThemeToggle.tsx` — new
- `website/src/components/Header.tsx` — dark: variants, ThemeToggle, GitHub icon, rename, tracking fix
- `website/src/components/ArticleCard.tsx` — dark: variants, border-only separator, uppercase tracking
- `website/src/components/Footer.tsx` — dark: variants, boundless.network, GitHub icon, remove About
- `website/src/components/ProofBadge.tsx` — dark: variants
- `website/src/components/ProofPanel.tsx` — dark: variants, en dashes

---

## Session 10:44

### Goal
Polish the frontend of a Next.js website (`verifiable-inference/website`) with UI improvements: light/dark theme toggle, layout alignment, typography fixes per Practical Typography guidelines, and copy/naming updates. Commit changes atomically and keep the PR description current.

### What we did
- **Installed `next-themes`** and wired up `ThemeProvider` + `ThemeToggle` (sun/moon icon) with `defaultTheme="system"`; added `darkMode: "class"` to Tailwind; updated all components with `dark:` variants
- **Fixed homepage hero**: removed duplicate `<h1>Verifiable AI News</h1>` (header already shows it), then later replaced the description text with the about-page hero copy ("News you can verify, not just trust")
- **Renamed** site from "Verifiable AI News" → "Verifiable News" across layout, header, metadata in all pages; renamed nav "Summaries" → "Feed"
- **Replaced GitHub text with icon** in header nav, grouped with ThemeToggle in a `gap-1` flex div; mirrored the icon in the footer
- **Aligned content widths**: removed `px-6` from ArticleCard's `<article>` element (was double-padding with container), switched cards to bottom-border separators instead of card boxes; moved hero into same feed column
- **Fixed footer**: corrected `boundless.xyz` → `boundless.network`, removed About link, replaced GitHub text with icon
- **Typography fixes** (4 separate commits):
  - Line heights: `leading-[1.75]`/`leading-[1.7]`/`leading-relaxed` → `leading-[1.4]` (140%, in 120–145% guideline range)
  - Kerning: added `font-kerning: normal` to body in globals.css
  - Uppercase letterspacing: `tracking-wide` (2.5%) → `tracking-wider` (5%); removed spurious tracking from non-uppercase nav links
  - Punctuation: `&apos;` → curly apostrophe (`'`), double-hyphen ` -- ` → en dash ` – ` in prose
- **Made 11 atomic commits total** — wrestled with staging interleaved changes; ended up resetting to base, saving final file state to `/tmp/vi-final/`, writing intermediate versions per-commit, then restoring finals
- **Pushed to `origin/sasha/design-cleanup`** and kept PR description updated after each batch

### Learnings
- `next-themes` requires `suppressHydrationWarning` on `<html>` and a `mounted` guard in the toggle component to avoid SSR hydration mismatch
- Atomic commits from a session where all changes landed in one pass require saving final files, resetting, and writing intermediate versions per commit — `git add -p` alone is fragile when hunks are tightly interleaved
- `sed -i ''` on macOS doesn't work cleanly on files with special characters; Python was more reliable for the en-dash replacement pass
- Tailwind's `tracking-wide` is only 0.025em (2.5%), well below the 5–12% guideline for all-caps labels — `tracking-wider` (0.05em) is the minimum compliant value

### Skills created/updated
None

### Files changed
- `website/src/app/globals.css` — light/dark body styles, font-kerning
- `website/src/app/layout.tsx` — ThemeProvider, suppressHydrationWarning, title rename
- `website/src/app/page.tsx` — hero copy, layout/padding adjustments
- `website/src/app/about/page.tsx` — dark: variants, title rename, punctuation fixes
- `website/src/app/articles/[id]/page.tsx` — dark: variants, title rename, punctuation, uppercase tracking
- `website/src/components/Header.tsx` — ThemeToggle, GitHub icon, Summaries→Feed, tracking fix
- `website/src/components/Footer.tsx` — boundless.network, GitHub icon, remove About link
- `website/src/components/ArticleCard.tsx` — dark: variants, remove card box, uppercase tracking, line-height
- `website/src/components/ProofBadge.tsx` — dark: variants
- `website/src/components/ProofPanel.tsx` — dark: variants, en-dash fix
- `website/src/components/ThemeProvider.tsx` — new file
- `website/src/components/ThemeToggle.tsx` — new file
- `website/tailwind.config.ts` — `darkMode: "class"`
- `website/package.json` / `package-lock.json` — next-themes dependency

---

## Session 11:17

### Goal
Redesign and polish the Verifiable News website: light/dark theme, typography audit, layout alignment, monumental hero, logo/favicon, copy edits, and atomic git commits throughout.

### What we did
- **Light/dark theme**: Installed `next-themes`, added `ThemeProvider`, `ThemeToggle` (sun/moon), enabled Tailwind `darkMode: "class"`, added `dark:` variants to all components and pages. Defaults to system theme.
- **Typography audit** (Practical Typography skill): Tightened line heights from 170–175% to 140%; enabled `font-kerning: normal`; fixed uppercase label letterspacing from 2.5% to 5%; removed spurious tracking on nav links; replaced straight apostrophes with curly; replaced `--` with proper en dashes (`&#x2013;`). Page titles switched from ` -- ` to ` | `.
- **Layout alignment**: Removed card boxes from article cards (border-bottom separators instead); aligned hero text and article content to same left edge; reduced top padding.
- **Monumental hero**: Bumped headline to `text-4xl`→`text-6xl`, full-width section with border separator from feed, generous top padding.
- **Article cards**: Headlines bumped to `text-2xl`/`text-3xl`, proof badge moved inline with source/date metadata, more vertical breathing room.
- **About page**: Section headings upgraded from tiny uppercase labels to bold `text-2xl`/`text-3xl` title case. Callout boxes replaced with sage-green left-border pull quotes. Spacing tightened (`mb-20/28` → `mb-12/16`, `mb-10` → `mb-6`). Hero moved to feed page; about now opens with "The Problem".
- **Logo/favicon**: Generated shield+checkmark SVG by hand (`logo.svg`, sage-500 `#8da86e`, transparent bg). Rasterized via `magick -density 1200` to 16/32/180/192/512px PNGs and `favicon.ico`. Logo added to header nav next to site name. Removed `next/image` in favor of plain `<img src="/logo.svg">` for crispness.
- **ProofPanel**: Removed collapsible dropdown and hover effect; always expanded, no toggle button.
- **Sage pastel backgrounds**: Page bg `surface-50` (`#F8F9F5`), cards `surface-100` (`#F1F4EC`), borders stay neutral zinc.
- **Base font size**: 18px mobile, 20px desktop (was 16px) — matches two Cmd+Plus zoom steps, scales whole site via rem.
- **Copy changes**: Site renamed "Verifiable AI News" → "Verifiable News"; "Summaries" → "Feed"; GitHub text → icon (grouped tightly with theme toggle); footer updated to `boundless.network`, GitHub icon, removed About link; hero copy updated with EU AI Act link (researched via search skill); hero copy split into paragraphs and merged back per user direction.
- **Atomic commits**: Manually reconstructed 7 clean logical commits by resetting, rebuilding state incrementally, then committing with `--force-with-lease`. Total ~20 commits pushed across the session.
- **PR description**: Updated twice to reflect all changes.

### Learnings
- `magick` SVG rasterization is poor for strokes — `polyline` with `stroke` didn't render. Converting stroke geometry to filled `<path>` d-attributes fixes it. High-density rendering (`-density 1200`) then downscale is required for clean small-size output.
- `git add -p` patch mode with interleaved changes across files is fragile when trying to split commits after the fact. Cleanest approach: stash, save file copies to `/tmp`, `git checkout -- .`, then rebuild each logical state and commit incrementally.
- `next-themes` requires `suppressHydrationWarning` on `<html>` and a mounted-check in the toggle component to avoid hydration mismatch (render a same-size placeholder before mount).
- `font-size` on `html` scales all Tailwind `rem`-based utilities proportionally — a simple way to "zoom" the whole site without touching individual classes.
- `:is(.dark) body` in global CSS is needed for dark mode body background when using class-based dark mode with `@apply`.

### Skills created/updated
None

### Files changed
- `website/src/app/globals.css`
- `website/src/app/layout.tsx`
- `website/src/app/page.tsx`
- `website/src/app/about/page.tsx`
- `website/src/app/articles/[id]/page.tsx`
- `website/src/components/Header.tsx`
- `website/src/components/Footer.tsx`
- `website/src/components/ArticleCard.tsx`
- `website/src/components/ProofBadge.tsx`
- `website/src/components/ProofPanel.tsx`
- `website/src/components/ThemeProvider.tsx` *(created)*
- `website/src/components/ThemeToggle.tsx` *(created)*
- `website/tailwind.config.ts`
- `website/package.json` / `package-lock.json`
- `website/public/logo.svg` *(created)*
- `website/public/logo.png`, `favicon.ico`, `favicon-32.png`, `favicon-16.png`, `apple-touch-icon.png`, `icon-192.png`, `icon-512.png` *(created)*
