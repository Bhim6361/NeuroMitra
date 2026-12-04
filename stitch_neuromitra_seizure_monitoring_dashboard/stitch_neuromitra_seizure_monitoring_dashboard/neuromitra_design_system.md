---
name: "NeuroMitra Clinical Monitor"
description: "Calm, high-legibility dark-navy clinical monitor design system for AI-powered EEG seizure detection and caregiver alerts."
---

## Overview

NeuroMitra is a calm clinical monitor for caregivers and clinicians reviewing continuous EEG recordings. The interface prioritizes 2-second scannability for a worried caregiver while keeping deeper clinical metrics, model explainability, and signal-quality controls one click away.

The visual language uses a **white and green glassy** aesthetic: a luminous mint-white canvas (`#F4FBF7`), frosted translucent white glass cards (`rgba(255, 255, 255, 0.80)` with backdrop blur), crisp emerald-tinted borders (`#CBEAD9`), and vibrant emerald-green accents (`#059669`), paired with restrained semantic status colors (`NORMAL`, `SEIZURE ALERT`, `UNCERTAIN`) that are always accompanied by icons and plain-language labels.

## Colors

The palette anchors on a clean **white and green glassy** clinical surface (`#F4FBF7` canvas, `#FFFFFF` frosted glass cards, `#CBEAD9` emerald-tinted glass borders) with high-contrast deep forest-slate typography (`#06281E`). Status colors are strictly semantic and never decorative.

- **Emerald Green Primary (`#059669`):** Primary interactive controls, active navigation, and brand mark.
- **Sage / Mint Info (`#0D9488`):** Secondary clinical metrics, CNN/RF comparison series, and informational callouts.
- **Normal (`#16A34A`):** Baseline non-seizure EEG state.
- **Seizure Alert (`#DC2626`):** High-priority seizure detection alert and onset markers.
- **Uncertain (`#D97706`):** Low signal quality or artefact segments requiring human review.

```yaml
colors:
  primary: "#059669"
  on-primary: "#1C1C1C"
  primary-container: "#D1FAE5"
  on-primary-container: "#064E3B"
  info: "#0D9488"
  on-info: "#1D1D1D"
  info-container: "#CCFBF1"
  on-info-container: "#134E4A"
  normal: "#16A34A"
  on-normal: "#272727"
  normal-container: "#DCFCE7"
  on-normal-container: "#14532D"
  seizure: "#DC2626"
  on-seizure: "#FFFFFF"
  seizure-container: "#FEE2E2"
  on-seizure-container: "#7F1D1D"
  uncertain: "#D97706"
  on-uncertain: "#2A2A2A"
  uncertain-container: "#FEF3C7"
  on-uncertain-container: "#78350F"
  light:
    background: "#F4FBF7"
    on-background: "#06281E"
    surface: "#FFFFFF"
    on-surface: "#06281E"
    surface-elevated: "#ECFDF5"
    on-surface-muted: "#3B6255"
    border: "#CBEAD9"
  dark:
    background: "#0B1220"
    on-background: "#F1F5F9"
    surface: "#121B2E"
    on-surface: "#F1F5F9"
    surface-elevated: "#18233B"
    on-surface-muted: "#94A3B8"
    border: "#1F2A44"
```

## Typography

**Inter** handles all UI labels, status sentences, and navigation for clean clinical legibility. **JetBrains Mono** is reserved for live simulation clocks (`T-02:00:00`), timestamps, EEG channel labels, and tabular numeric KPIs. Every number uses `tabular-nums` so live updates never jitter.

```yaml
typography:
  display-lg:
    fontFamily: "Inter"
    fontSize: 40px
    fontWeight: 700
    lineHeight: 48px
    letterSpacing: -0.5px
  display-lg-mobile:
    fontFamily: "Inter"
    fontSize: 28px
    fontWeight: 700
    lineHeight: 34px
    letterSpacing: -0.25px
  headline-lg:
    fontFamily: "Inter"
    fontSize: 24px
    fontWeight: 600
    lineHeight: 32px
    letterSpacing: -0.25px
  headline-md:
    fontFamily: "Inter"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 26px
    letterSpacing: 0px
  body-lg:
    fontFamily: "Inter"
    fontSize: 16px
    fontWeight: 400
    lineHeight: 24px
    letterSpacing: 0px
  body-md:
    fontFamily: "Inter"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 20px
    letterSpacing: 0px
  label-lg:
    fontFamily: "Inter"
    fontSize: 14px
    fontWeight: 600
    lineHeight: 20px
    letterSpacing: 0.1px
  label-sm:
    fontFamily: "Inter"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0.2px
  mono-clock:
    fontFamily: "JetBrains Mono"
    fontSize: 28px
    fontWeight: 700
    lineHeight: 34px
    letterSpacing: 0px
  mono-md:
    fontFamily: "JetBrains Mono"
    fontSize: 14px
    fontWeight: 500
    lineHeight: 20px
    letterSpacing: 0px
  mono-sm:
    fontFamily: "JetBrains Mono"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0px
```

## Layout & Spacing

Desktop layouts use a 12-column fluid grid capped at `1440px` with a collapsible `256px` left sidebar, a `64px` top utility bar, and a sticky safety disclaimer footer. Tablet collapses to a single column with the patient status and countdown pinned first. Mobile caregiver view (`390px`) strips clinical chrome down to status badge, countdown, notification card, event log, and emergency call action. All spacing follows an `8px` base grid.

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 16px
  gutter-lg: 24px
  gutter-xl: 32px
  section: 48px
  page-margin: 24px
```

## Elevation & Depth

Hierarchy is established through tonal surface stepping (`#0B1220` canvas → `#121B2E` card → `#18233B` elevated panel) paired with crisp `1px` borders (`#1F2A44`) and soft ambient shadows (`0 8px 24px rgba(2, 6, 23, 0.35)`). Avoid heavy drop shadows or neon glow blobs; reserve a subtle `1.5s` red edge pulse exclusively for active `SEIZURE ALERT` transitions.

## Shapes

Cards use generous `16px` corners (`rounded-lg`) for a calm, approachable clinical feel. Inner sub-panels and charts use `12px`, buttons and inputs use `8px`, and status badges use `9999px` pill geometry.

```yaml
rounded:
  sm: 4px
  DEFAULT: 8px
  md: 12px
  lg: 16px
  xl: 24px
  full: 9999px
```

## Motion & Micro-interaction

Motion is restrained and clinical. Interactive controls respond in `100ms`, drawers and notification cards enter smoothly in `220ms`, and the seizure alert edge glow pulses over `1500ms`. All animations honor `prefers-reduced-motion` and animate only `transform`, `opacity`, and `color`.

```yaml
motion:
  state-change:
    duration: 100ms
    delay: 0ms
    timingFunction: ease-out
  surface-enter:
    duration: 220ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
  alert-pulse:
    duration: 1500ms
    delay: 0ms
    timingFunction: ease-in-out
```

## Voice & Content Strategy

Copy is calm, plain-spoken, and reassuring—written so a worried caregiver understands the patient's state in 2 seconds. Never claim a medical "diagnosis" or "guaranteed prediction". Always pair status colors with explicit icons and text labels (`Normal`, `Seizure Alert`, `Uncertain — Review Needed`), and carry the research prototype disclaimer in every page footer.

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Badge** → `@components/badge.html` — `badge-numeric`, `badge-dot`
- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Table** → `@components/table.html` — `table-standard`, `table-interactive`, `table-selectable`
- **Typography** → `@components/typography.html` — `typography-display`, `typography-body`, `typography-label`
