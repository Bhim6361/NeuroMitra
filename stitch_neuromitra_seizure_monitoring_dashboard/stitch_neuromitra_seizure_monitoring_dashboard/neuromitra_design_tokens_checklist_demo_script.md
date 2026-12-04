# NeuroMitra — Design Tokens, Screenshot Checklist & 90-Second Demo Script

## 1. Design Tokens Table

| Category | Token | Dark Mode Value | Light Mode Value | Usage |
| :--- | :--- | :--- | :--- | :--- |
| **Background** | `--bg-canvas` | `#0B1220` | `#F8FAFC` | App shell & page canvas |
| **Surface** | `--bg-surface` | `#121B2E` | `#FFFFFF` | Cards, sidebar, top bar |
| **Surface Elevated** | `--bg-elevated` | `#18233B` | `#F1F5F9` | Sub-panels, table headers, inputs |
| **Border** | `--border-default` | `#1F2A44` | `#CBD5E1` | 1px card & divider borders |
| **Text Primary** | `--text-primary` | `#F1F5F9` | `#0F172A` | Headings, KPIs, body copy |
| **Text Muted** | `--text-muted` | `#94A3B8` | `#475569` | Captions, axis labels, disclaimers |
| **Accent Teal** | `--accent-primary` | `#14B8A6` | `#0D9488` | Primary buttons, active nav, 1D-CNN series |
| **Info Blue** | `--accent-info` | `#3B82F6` | `#2563EB` | Random Forest series, secondary metrics |
| **Status: NORMAL** | `--status-normal` | `#22C55E` | `#16A34A` | Baseline non-seizure state |
| **Status: SEIZURE** | `--status-seizure` | `#EF4444` | `#DC2626` | Seizure alert, onset line, edge glow |
| **Status: UNCERTAIN** | `--status-uncertain` | `#F59E0B` | `#D97706` | Artefact / low-quality human review |
| **Spacing Grid** | `base = 8px` | `4, 8, 16, 24, 32, 48px` | `4, 8, 16, 24, 32, 48px` | 8px spacing scale, 12-col at 1440px |
| **Border Radius** | `card / control / pill` | `16px / 8px / 9999px` | `16px / 8px / 9999px` | Cards (16px), buttons (8px), badges (pill) |
| **Type: UI** | `Inter` | `40 / 24 / 18 / 16 / 14 / 12px` | `40 / 24 / 18 / 16 / 14 / 12px` | Headings, body, labels |
| **Type: Mono** | `JetBrains Mono` | `28 / 14 / 12px` | `28 / 14 / 12px` | Clocks (`T-02:00:00`), tabular KPIs |
| **Shadow** | `--shadow-card` | `0 8px 24px rgba(2,6,23,0.35)` | `0 4px 16px rgba(15,23,42,0.08)` | Soft card elevation |

---

## 2. Screenshot Checklist (Demo Slides)

- [ ] **1. Overview (Home)** — Dark theme, `chb01` selected, `NORMAL` hero badge, 5 KPI tiles, mini sparkline, 24h timeline.
- [ ] **2. Live Monitor / EEG Replay** — 6-channel scrolling EEG trace, true seizure onset/end annotation overlay, signal-quality meters.
- [ ] **3. Live Simulation — Playing (Normal)** — `T-01:42:00`, green timeline bars, 300x speed active.
- [ ] **3b. Live Simulation — Alert Fired (Compare Mode)** — Red 1.5s edge glow, `SEIZURE ALERT` badge, `T-00:00:08`, RF vs CNN stacked badges, caregiver push card.
- [ ] **3c. Live Simulation — Empty (< 2h available)** — Amber banner showing actual recording duration.
- [ ] **3d. Live Simulation — Error (Missing file)** — Graceful error state with recovery CTA.
- [ ] **4. Performance & Evaluation** — LOPO table with `chb01` highlighted, ROC/PR curves, confusion matrix, operating-point marker.
- [ ] **5. Model Insights** — RF top-15 band-power feature importance, CNN training/validation curves, saliency heat overlay.
- [ ] **6. Signal Quality & Uncertain Review** — Gallery of `UNCERTAIN` segments + detail drawer with Mark Normal / Seizure / Skip.
- [ ] **7. Alerts & Caregiver (Desktop + Mobile View)** — Alert history, contact list, and 390px Caregiver Mobile View.
- [ ] **8. Data & Pipeline** — CHB-MIT dataset browser + 4-step pipeline stepper + privacy note.
- [ ] **9. Settings & About** — Light theme toggle, threshold sliders, Team TechNova credits.

---

## 3. 90-Second Click-Through Demo Script

1. **0:00–0:15 — Overview (`1_Overview.py`)**:
   "NeuroMitra is a calm clinical monitor for caregivers and clinicians. In two seconds, a caregiver sees `NORMAL — All channels steady` for patient `chb01`, alongside our 24-hour timeline and leave-one-patient-out KPIs."
2. **0:15–0:40 — 2 Hours Before Detection (`3_Live_Simulation.py`)**:
   Click **Start Live Simulation (2h)**. Set speed to `300x` and enable **Compare (RF vs CNN)**. Scrub near `T-00:00:30` and let it play across the threshold: "As rhythmic spike-waves build, both models cross the 0.65 threshold for 3 consecutive 4-second windows—firing the caregiver push notification at `T-00:00:08` before annotated onset."
3. **0:40–0:55 — Performance & Evaluation (`4_Performance_Evaluation.py`)**:
   "All metrics are evaluated patient-wise (leave-one-patient-out) on CHB-MIT—94.2% sensitivity, 0.18 false alarms/hour, 6.4s median delay—with ROC curves and operating-point trade-offs."
4. **0:55–1:10 — Signal Quality & Uncertain Review (`6_Signal_Quality_Review.py`)**:
   "When EEG has motion artefact or flat channels, NeuroMitra never guesses—it marks the segment `UNCERTAIN` and routes it here for human review." Click **Mark as normal** to show optimistic UI + counter update.
5. **1:10–1:30 — Caregiver Mobile View (`7_Alerts_Caregiver.py`)**:
   Toggle **Mobile Caregiver View**: "On a caregiver's phone, all clinical clutter disappears—only the status badge, time since alert, acknowledgment button, and emergency call."

---

## 4. Plugging Real Backend Data into `mock_data.py`

Replace the generator functions in `mock_data.py` with calls to your inference/storage layer while keeping the exact return schemas:
- `get_live_windows(patient_id, recording_id)` → list of `{"t": float, "samples": list[list[float]] (6xN), "status": "NORMAL"|"SEIZURE_ALERT"|"UNCERTAIN", "prob_seizure": float, "quality_score": float}`
- `get_lopo_evaluations()` → list of `{"patient": str, "model": str, "sensitivity": float, "false_alarms_per_hour": float, "detection_delay_s": float, "pct_uncertain": float, "confusion_matrix": [[int, int], [int, int]]}`
- `get_rf_feature_importance()` → DataFrame with `feature`, `band`, `importance`
- `get_cnn_training_curves()` → DataFrame with `epoch`, `train_loss`, `val_loss`, `train_acc`, `val_acc`
