"""CSS and visual tokens reproducing NeuroMitra's warm-stone glassmorphism UI."""

from __future__ import annotations

import streamlit as st

NEUROMITRA_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@600;700&family=Work+Sans:wght@400;500;600&family=Red+Hat+Mono:wght@500;700&display=swap');

.stApp {
  background: radial-gradient(circle at 18% 15%, #EFE9E0 0%, #DDD4C7 45%, #C9BEB0 100%) !important;
  color: #1F1B18;
  font-family: 'Work Sans', sans-serif;
}

.frosted-panel {
  background: rgba(244, 240, 234, 0.78);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border: 1px solid rgba(255, 255, 255, 0.85);
  border-radius: 28px;
  padding: 1.25rem 1.4rem;
  box-shadow: 0 20px 50px rgba(31, 27, 24, 0.10), inset 0 1px 0 rgba(255, 255, 255, 0.85);
}

.frosted-card {
  background: rgba(249, 247, 243, 0.85);
  border: 1px solid rgba(255, 255, 255, 0.9);
  border-radius: 20px;
  padding: 1.15rem 1.25rem;
  box-shadow: 0 8px 24px rgba(31, 27, 24, 0.05), inset 0 1px 0 rgba(255, 255, 255, 0.9);
}

.header-pill-bar {
  background: rgba(244, 240, 234, 0.78);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border: 1px solid rgba(255, 255, 255, 0.85);
  border-radius: 9999px;
  padding: 0.65rem 1.1rem;
  box-shadow: 0 14px 36px rgba(31, 27, 24, 0.09), inset 0 1px 0 rgba(255, 255, 255, 0.85);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  margin-bottom: 0.85rem;
}

.nm-logo-badge {
  width: 38px;
  height: 38px;
  border-radius: 9999px;
  background: #F4F0EA;
  border: 1px solid #FFFFFF;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-family: 'Outfit', sans-serif;
  font-weight: 700;
  font-size: 18px;
  color: #1F1B18;
  box-shadow: 0 2px 6px rgba(31, 27, 24, 0.08);
}

.nm-command-pill {
  flex: 1 1 260px;
  max-width: 460px;
  display: flex;
  align-items: center;
  gap: 0.55rem;
  background: #F4F0EA;
  border: 1px solid #FFFFFF;
  border-radius: 9999px;
  padding: 0.42rem 0.9rem;
  font-size: 13.5px;
  color: #1F1B18;
}

.nm-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  border-radius: 9999px;
  padding: 0.25rem 0.7rem;
  font-size: 11px;
  font-weight: 600;
  line-height: 1.3;
  white-space: nowrap;
}

.nm-pill-neutral {
  background: #E5DED4;
  color: #1F1B18;
  border: 1px solid #FFFFFF;
}

.nm-pill-normal {
  background: #D5EBE4;
  color: #0A473A;
}

.nm-pill-alert {
  background: #FEE2E2;
  color: #991B1B;
}

.nm-pill-warn {
  background: #FEF3C7;
  color: #92400E;
}

.nm-pill-mono {
  font-family: 'Red Hat Mono', monospace;
}

.peak-card-blue {
  background-color: #0B1120;
  background-image: radial-gradient(circle at 50% 28%, rgba(37, 99, 235, 0.34) 0%, rgba(11, 17, 32, 0.98) 70%);
  border: 1.5px solid rgba(59, 130, 246, 0.75);
  border-radius: 20px;
  padding: 1rem 1.1rem;
  color: #FFFFFF;
  box-shadow: 0 10px 28px rgba(37, 99, 235, 0.22), inset 0 0 20px rgba(37, 99, 235, 0.14);
  min-height: 235px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

.peak-card-emerald {
  background-color: #081614;
  background-image: radial-gradient(circle at 50% 28%, rgba(16, 185, 129, 0.30) 0%, rgba(8, 22, 20, 0.98) 70%);
  border: 1.5px solid rgba(16, 185, 129, 0.75);
  border-radius: 20px;
  padding: 1rem 1.1rem;
  color: #FFFFFF;
  box-shadow: 0 10px 28px rgba(16, 185, 129, 0.20), inset 0 0 20px rgba(16, 185, 129, 0.14);
  min-height: 235px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

.peak-path {
  stroke-dasharray: 420;
  stroke-dashoffset: 420;
  animation: drawPeak 1.25s cubic-bezier(0.22, 1, 0.36, 1) forwards;
}

.peak-dot {
  opacity: 0;
  animation: popDot 0.4s ease-out 0.9s forwards;
}

@keyframes drawPeak {
  to {
    stroke-dashoffset: 0;
  }
}

@keyframes popDot {
  from {
    opacity: 0;
    transform: scale(0.5);
  }
  to {
    opacity: 1;
    transform: scale(1);
  }
}

.nm-mono-lg {
  font-family: 'Red Hat Mono', monospace;
  font-size: 28px;
  line-height: 34px;
  font-weight: 700;
  letter-spacing: -0.4px;
  font-variant-numeric: tabular-nums;
}

.nm-headline-lg {
  font-family: 'Outfit', sans-serif;
  font-size: 26px;
  line-height: 32px;
  font-weight: 700;
  letter-spacing: -0.3px;
}

.nm-headline-md {
  font-family: 'Outfit', sans-serif;
  font-size: 18px;
  line-height: 24px;
  font-weight: 600;
}

.nm-muted {
  color: #575049;
  font-size: 13px;
}

.nm-mini-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.75rem;
  border-top: 1px solid rgba(31, 27, 24, 0.1);
  padding-top: 0.65rem;
  margin-top: 0.65rem;
}

.nm-footer-note {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  font-size: 12px;
  color: #1F1B18;
  padding: 0.35rem 0.25rem 0 0.25rem;
}

/* Espresso primary pill button overrides via explicit widget keys */
.st-key-overview_primary_action button,
.st-key-caregiver_primary_action button,
.st-key-analyze_eeg_btn button,
.st-key-sidebar_test_api button {
  background-color: #1F1B18 !important;
  color: #FFFFFF !important;
  border: 1px solid #1F1B18 !important;
  border-radius: 9999px !important;
  font-weight: 600 !important;
}

.st-key-overview_primary_action button:hover,
.st-key-caregiver_primary_action button:hover,
.st-key-analyze_eeg_btn button:hover,
.st-key-sidebar_test_api button:hover {
  opacity: 0.9;
}

@media (prefers-reduced-motion: reduce) {
  .peak-path,
  .peak-dot {
    animation: none !important;
    stroke-dashoffset: 0 !important;
    opacity: 1 !important;
  }
}
</style>
"""


def inject_neuromitra_styles() -> None:
    """Inject NeuroMitra glassmorphism and dark peak-card CSS via st.html."""
    st.html(NEUROMITRA_CSS)
