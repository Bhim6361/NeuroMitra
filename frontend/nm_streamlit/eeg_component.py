"""Interactive Multi-Channel EEG Waveform Viewer built with Streamlit CCv2."""

from __future__ import annotations

from typing import Any
import streamlit as st

_EEG_HTML = """
<div class="eeg-box">
  <div class="eeg-toolbar">
    <span id="eeg-ch-summary" class="eeg-summary">4-Ch Scalp EEG · Fp1-F7 → P7-O1</span>
    <div class="eeg-controls">
      <span id="eeg-time-label" class="eeg-time">04.2s / 10.0s</span>
      <button id="eeg-speed-btn" type="button" class="eeg-pill-btn" title="Cycle playback speed">1×</button>
      <button id="eeg-restart-btn" type="button" class="eeg-pill-btn" title="Restart playback" aria-label="Restart playback">↺</button>
      <button id="eeg-play-btn" type="button" class="eeg-play-btn" title="Play or pause EEG replay" aria-label="Play or pause">❚❚</button>
    </div>
  </div>
  <div class="eeg-canvas-wrap">
    <canvas id="eeg-canvas"></canvas>
    <div id="eeg-tooltip" class="eeg-tooltip hidden"></div>
  </div>
  <input id="eeg-scrubber" type="range" min="0" max="10" step="0.05" value="4.2" aria-label="EEG timeline scrubber" class="eeg-scrubber" />
</div>
"""

_EEG_CSS = """
.eeg-box {
  background: rgba(234, 227, 217, 0.78);
  border: 1px solid rgba(255, 255, 255, 0.92);
  border-radius: 18px;
  padding: 12px 14px;
  font-family: 'Work Sans', system-ui, sans-serif;
  color: #1F1B18;
  box-sizing: border-box;
}
.eeg-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}
.eeg-summary {
  font-family: 'Red Hat Mono', ui-monospace, monospace;
  font-size: 12px;
  color: #575049;
}
.eeg-controls {
  display: flex;
  align-items: center;
  gap: 6px;
}
.eeg-time {
  font-family: 'Red Hat Mono', ui-monospace, monospace;
  font-size: 12px;
  color: #1F1B18;
  font-variant-numeric: tabular-nums;
  margin-right: 4px;
}
.eeg-pill-btn {
  height: 28px;
  min-width: 28px;
  padding: 0 8px;
  border-radius: 9999px;
  border: 1px solid #FFFFFF;
  background: #F4F0EA;
  color: #1F1B18;
  font-family: 'Red Hat Mono', ui-monospace, monospace;
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
}
.eeg-pill-btn:hover {
  background: #EAE3D9;
}
.eeg-play-btn {
  height: 28px;
  width: 28px;
  border-radius: 9999px;
  border: 1px solid #1F1B18;
  background: #1F1B18;
  color: #FFFFFF;
  font-size: 11px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.eeg-canvas-wrap {
  position: relative;
  width: 100%;
  height: 175px;
}
#eeg-canvas {
  width: 100%;
  height: 175px;
  display: block;
  border-radius: 8px;
  cursor: crosshair;
}
.eeg-tooltip {
  position: absolute;
  top: 6px;
  right: 8px;
  padding: 3px 9px;
  border-radius: 9999px;
  background: rgba(31, 27, 24, 0.9);
  color: #FFFFFF;
  font-family: 'Red Hat Mono', ui-monospace, monospace;
  font-size: 11px;
  pointer-events: none;
}
.hidden {
  display: none;
}
input[type="range"].eeg-scrubber {
  -webkit-appearance: none;
  appearance: none;
  width: 100%;
  background: transparent;
  cursor: pointer;
  margin-top: 6px;
}
input[type="range"].eeg-scrubber::-webkit-slider-runnable-track {
  height: 6px;
  border-radius: 9999px;
  background: #D8D0C5;
}
input[type="range"].eeg-scrubber::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  margin-top: -5px;
  height: 16px;
  width: 16px;
  border-radius: 9999px;
  background: #1F1B18;
  border: 2px solid #FFFFFF;
  box-shadow: 0 2px 6px rgba(31, 27, 24, 0.25);
}
"""

_EEG_JS = """
const INSTANCE_STATE = new WeakMap();

export default function (component) {
  const { data, parentElement } = component;
  const canvas = parentElement.querySelector("#eeg-canvas");
  const scrubber = parentElement.querySelector("#eeg-scrubber");
  const timeLabel = parentElement.querySelector("#eeg-time-label");
  const summaryLabel = parentElement.querySelector("#eeg-ch-summary");
  const playBtn = parentElement.querySelector("#eeg-play-btn");
  const speedBtn = parentElement.querySelector("#eeg-speed-btn");
  const restartBtn = parentElement.querySelector("#eeg-restart-btn");
  const tooltip = parentElement.querySelector("#eeg-tooltip");
  if (!canvas || !scrubber) return;

  let st = INSTANCE_STATE.get(parentElement);
  if (!st) {
    st = {
      playhead: Number(data?.initialPlayhead ?? 4.2),
      isPlaying: true,
      speeds: [0.5, 1, 2],
      speedIdx: 1,
      lastTime: null,
      rafId: null,
      observer: null,
      signal: null,
      classification: "NORMAL",
      lastSignalId: null,
      hoverX: null
    };
    INSTANCE_STATE.set(parentElement, st);
  }

  st.signal = data?.signal || null;
  st.classification = data?.classification || "NORMAL";
  const nextId = data?.segmentId || "";
  if (st.lastSignalId !== nextId) {
    st.lastSignalId = nextId;
    st.playhead = Number(data?.initialPlayhead ?? 0);
  }

  const duration = Number(st.signal?.durationSec || 10);
  scrubber.max = String(duration);
  if (st.playhead > duration) st.playhead = 0;
  scrubber.value = st.playhead.toFixed(2);

  const channels = st.signal?.channels || [];
  if (summaryLabel && channels.length > 0) {
    summaryLabel.textContent = channels.length > 1
      ? `${channels.length}-Ch Scalp EEG · ${channels[0].name} → ${channels[channels.length - 1].name}`
      : `1-Ch Scalp EEG · ${channels[0].name}`;
  }

  function updateTimeText() {
    const d = Number(st.signal?.durationSec || 10);
    timeLabel.textContent = `${st.playhead.toFixed(1).padStart(4, "0")}s / ${d.toFixed(1).padStart(4, "0")}s`;
  }

  function getTraceColor() {
    if (st.classification === "SEIZURE ALERT") return "#991B1B";
    if (st.classification === "UNCERTAIN") return "#92400E";
    return "#0D5C4B";
  }

  function draw() {
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(240, rect.width || 540);
    const cssH = Math.max(150, rect.height || 175);
    const dpr = window.devicePixelRatio || 1;

    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const dur = Number(st.signal?.durationSec || 10);
    const leftPad = 54;
    const bottomPad = 16;
    const plotW = Math.max(100, cssW - leftPad - 6);
    const plotH = cssH - bottomPad;

    ctx.strokeStyle = "rgba(31, 27, 24, 0.08)";
    ctx.fillStyle = "#575049";
    ctx.font = '500 10px "Red Hat Mono", monospace';
    ctx.lineWidth = 1;

    for (let i = 0; i <= 5; i++) {
      const frac = i / 5;
      const x = leftPad + frac * plotW;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, plotH);
      ctx.stroke();
      const lbl = `${(frac * dur).toFixed(1)}s`;
      const tx = i === 5 ? x - 26 : (i === 0 ? x + 2 : x - 12);
      ctx.fillText(lbl, tx, cssH - 3);
    }

    const windows = st.signal?.highlightWindows || [];
    for (const hw of windows) {
      const x1 = leftPad + (Math.max(0, hw.startSec) / dur) * plotW;
      const x2 = leftPad + (Math.min(dur, hw.endSec) / dur) * plotW;
      if (x2 > x1) {
        ctx.fillStyle = hw.type === "seizure" ? "rgba(185, 28, 28, 0.09)" : "rgba(180, 83, 9, 0.09)";
        ctx.fillRect(x1, 0, x2 - x1, plotH);
      }
    }

    const chList = st.signal?.channels || [];
    const numCh = Math.max(1, chList.length);
    const rowH = plotH / numCh;

    for (let c = 0; c < numCh; c++) {
      const cy = rowH * c + rowH / 2;
      ctx.strokeStyle = "rgba(31, 27, 24, 0.06)";
      ctx.beginPath();
      ctx.moveTo(leftPad, cy);
      ctx.lineTo(leftPad + plotW, cy);
      ctx.stroke();

      const ch = chList[c];
      ctx.fillStyle = "#575049";
      ctx.fillText((ch?.name || `Ch ${c + 1}`).slice(0, 7), 4, cy + 3);

      const arr = ch?.samples || [];
      if (arr.length > 1) {
        let sum = 0;
        for (let i = 0; i < arr.length; i++) sum += Number(arr[i]) || 0;
        const mean = sum / arr.length;
        let maxAbs = 1e-6;
        for (let i = 0; i < arr.length; i++) {
          const diff = Math.abs((Number(arr[i]) || 0) - mean);
          if (diff > maxAbs) maxAbs = diff;
        }
        const scale = (rowH * 0.38) / maxAbs;
        const steps = Math.min(Math.floor(plotW), arr.length);

        ctx.beginPath();
        ctx.strokeStyle = getTraceColor();
        ctx.lineWidth = 1.4;
        for (let s = 0; s < steps; s++) {
          const idx = Math.min(arr.length - 1, Math.floor((s / (steps - 1)) * (arr.length - 1)));
          const x = leftPad + (s / (steps - 1)) * plotW;
          const py = cy - ((Number(arr[idx]) || 0) - mean) * scale;
          if (s === 0) ctx.moveTo(x, py);
          else ctx.lineTo(x, py);
        }
        ctx.stroke();
      }
    }

    const px = leftPad + (st.playhead / dur) * plotW;
    ctx.strokeStyle = "#1F1B18";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, plotH);
    ctx.stroke();

    ctx.fillStyle = "#1F1B18";
    ctx.beginPath();
    ctx.arc(px, 4, 3, 0, Math.PI * 2);
    ctx.fill();
  }

  playBtn.onclick = () => {
    st.isPlaying = !st.isPlaying;
    playBtn.textContent = st.isPlaying ? "❚❚" : "▶";
    st.lastTime = null;
  };

  speedBtn.onclick = () => {
    st.speedIdx = (st.speedIdx + 1) % st.speeds.length;
    speedBtn.textContent = `${st.speeds[st.speedIdx]}×`;
  };

  restartBtn.onclick = () => {
    st.playhead = 0;
    scrubber.value = "0";
    updateTimeText();
    draw();
  };

  scrubber.oninput = (e) => {
    const dur = Number(st.signal?.durationSec || 10);
    st.playhead = Math.max(0, Math.min(dur, Number(e.target.value) || 0));
    updateTimeText();
    draw();
  };

  canvas.onmousemove = (e) => {
    const rect = canvas.getBoundingClientRect();
    const leftPad = 54;
    const plotW = Math.max(100, rect.width - leftPad - 6);
    const relX = Math.max(0, Math.min(plotW, e.clientX - rect.left - leftPad));
    const dur = Number(st.signal?.durationSec || 10);
    const t = (relX / plotW) * dur;
    tooltip.textContent = `t = ${t.toFixed(2)}s`;
    tooltip.classList.remove("hidden");
  };

  canvas.onmouseleave = () => {
    tooltip.classList.add("hidden");
  };

  canvas.onclick = (e) => {
    const rect = canvas.getBoundingClientRect();
    const leftPad = 54;
    const plotW = Math.max(100, rect.width - leftPad - 6);
    const relX = Math.max(0, Math.min(plotW, e.clientX - rect.left - leftPad));
    const dur = Number(st.signal?.durationSec || 10);
    st.playhead = (relX / plotW) * dur;
    scrubber.value = st.playhead.toFixed(2);
    updateTimeText();
    draw();
  };

  if (!st.observer && typeof ResizeObserver !== "undefined") {
    st.observer = new ResizeObserver(() => draw());
    st.observer.observe(canvas);
  }

  if (!st.rafId) {
    const tick = (now) => {
      if (st.isPlaying) {
        if (st.lastTime !== null) {
          const dt = (now - st.lastTime) / 1000;
          const dur = Number(st.signal?.durationSec || 10);
          st.playhead = (st.playhead + dt * st.speeds[st.speedIdx]) % dur;
          scrubber.value = st.playhead.toFixed(2);
          updateTimeText();
          draw();
        }
        st.lastTime = now;
      } else {
        st.lastTime = null;
      }
      st.rafId = requestAnimationFrame(tick);
    };
    st.rafId = requestAnimationFrame(tick);
  }

  updateTimeText();
  draw();

  return () => {
    if (st.rafId) {
      cancelAnimationFrame(st.rafId);
      st.rafId = null;
    }
    if (st.observer) {
      st.observer.disconnect();
      st.observer = null;
    }
  };
}
"""

_EEG_VIEWER = st.components.v2.component(
    "neuromitra_eeg_viewer",
    html=_EEG_HTML,
    css=_EEG_CSS,
    js=_EEG_JS,
)


def render_eeg_waveform_viewer(
    segment: dict[str, Any],
    *,
    key: str = "eeg_viewer_main",
) -> None:
    """Mount the interactive CCv2 multi-channel EEG waveform viewer."""
    initial_playhead = (
        4.2 if segment.get("id") == "demo-seizure" else 0.0
    )
    _EEG_VIEWER(
        key=key,
        data={
            "segmentId": segment.get("id", "demo"),
            "classification": segment.get("classification", "NORMAL"),
            "signal": segment.get("signal", {}),
            "initialPlayhead": initial_playhead,
        },
    )
