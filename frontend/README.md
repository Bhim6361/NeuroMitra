# NeuroMitra — AI-Powered EEG Seizure Detection & Caregiver Alert Dashboard (Frontend)

Frontend web dashboard for **NeuroMitra** (Team TechNova), an AI-powered EEG seizure detection, signal-quality gating, and caregiver alert system.

> **Demo Notice:** When the Python FastAPI backend is not connected, **all EEG waveforms, classification states, confidence scores, and metrics are simulated demo data** (clearly badged `DEMO DATA` in the UI) for project demonstration purposes. Live ML inference and real EEG file processing are handled separately by the teammates' FastAPI backend.

---

## Frontend Features

- **Multi-Channel Scalp EEG Visualization & Playback**: HiDPI canvas rendering (`Fp1-F7`, `F7-T7`, `T7-P7`, `P7-O1` or backend-provided channels) with play/pause, restart, `0.5× / 1× / 2×` speed toggle, timeline scrubber, click-to-scrub, and hover timestamp readout.
- **Three Classification States**: Clear visual indicators for **`NORMAL`**, **`SEIZURE ALERT`**, and **`UNCERTAIN`** (signal-quality gated for human review).
- **Experimental 2-Hour Seizure-Risk Forecast Panel**: Displays backend-provided risk score, risk status (`Low risk`, `Moderate risk`, `Risk elevated`), prediction timestamp, and EEG data freshness (`Fresh` vs `Stale > 5m`). Clearly distinguishes `"Risk elevated"` (forecast that a seizure may occur within the next 2 hours; not a confirmed seizure) from `"Seizure detected"` (shown only when explicitly reported by the backend), with loading, offline/API error, stale-data, and valid-prediction states.
- **Model Comparison & Metrics**: Switch between **Compact CNN** and **Random Forest** (`cnn` / `rf`) and inspect seizure sensitivity, clean signal pass rate, false alarms per hour, detection delay, and uncertain gated percentage.
- **EEG Recording Upload**: Drag-and-drop or browse `.edf`, `.csv`, `.npy`, `.json`, or `.txt` EEG files to send to `POST /api/analyze`, with loading indicators, API connection status (`Live API` / `Demo Mode`), and error banners.
- **Caregiver Alerts & Human Review Log**: Dispatch caregiver alerts, trigger clinician/caregiver review requests, filter alert history (`All`, `Seizure`, `Needs Review`), confirm or mark false alarms, add inline review notes, and export to CSV.
- **Responsive Design**: Works across desktop and mobile viewports with a warm-stone frosted glassmorphism interface.

---

## Project Structure

- [index.html](./index.html) — Primary frontend entry point (and synced [code.html](./code.html)).
- [styles.css](./styles.css) — Custom backdrop, glassmorphism panels/cards, peak-chart glow styling, animations, and scrubber styles.
- [app.js](./app.js) — Application state, `[BACKEND PLACEHOLDERS]` (`API_ENDPOINTS` and `API_FIELD_PLACEHOLDERS`), EEG canvas renderer, upload handler, and caregiver alert/review logic.

---

## How to Run Locally

1. Open a terminal in the project folder and start a local static HTTP server:
   ```bash
   python -m http.server 5500
   ```
   *(Or use VS Code **Live Server** or `npx serve .`)*
2. Open **http://localhost:5500** in your browser.
3. To connect to the Python FastAPI backend (default `http://localhost:8000`), click the **`Demo Mode`** pill in the top-right header, enter the backend URL, and click **Test & Save**.

---

## FastAPI Backend Integration Contract

All expected endpoints and JSON field names are centralized at the top of [app.js](./app.js) under `API_ENDPOINTS` and `API_FIELD_PLACEHOLDERS`. Make sure FastAPI enables CORS for the frontend origin:

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

### 1. `GET /api/health`
Checks whether the backend is online.
```json
{
  "status": "ok",
  "service": "neuromitra-api",
  "models": ["cnn", "rf"],
  "sampling_rate_hz": 256
}
```

### 1B. `GET /api/risk-forecast`
Returns the experimental 2-hour seizure-risk forecast for the current patient/model (also accepted optionally as `risk_forecast` inside `POST /api/analyze`).
- **Query params sent by frontend**: `patient_id` *(optional)*, `model` (`"cnn"` or `"rf"`), `horizon_hours=2`
```json
{
  "risk_score": 0.72,
  "status": "Risk elevated",
  "seizure_detected": false,
  "prediction_timestamp": "2026-12-03T17:10:00Z",
  "eeg_timestamp": "2026-12-03T17:09:42Z",
  "data_age_sec": 18,
  "is_stale": false,
  "horizon_hours": 2,
  "model_name": "Experimental 2-Hr Forecast",
  "summary": "Experimental 2-hour forecast only — not a confirmed seizure or medical diagnosis."
}
```
> Field names and horizon/staleness defaults are configurable in `RISK_FIELD_PLACEHOLDERS` and `RISK_FORECAST_CONFIG` (`defaultHorizonHours: 2`, `staleThresholdSec: 300`) at the top of [app.js](./app.js).

### 2. `POST /api/analyze` (`multipart/form-data`)
Accepts an uploaded EEG recording (`file`, `model`, optional `patient_id`) and returns signals, classification, confidence, and optional metrics.
```json
{
  "recording_id": "rec_001",
  "filename": "chb01_03.edf",
  "patient_id": "chb01",
  "sampling_rate_hz": 256,
  "duration_sec": 10.0,
  "channels": ["Fp1-F7", "F7-T7", "T7-P7", "P7-O1"],
  "active_model": "cnn",
  "segments": [
    {
      "segment_id": "seg_01",
      "label": "Segment #01 · Window 1",
      "window_label": "00:00–00:10s",
      "start_sec": 0.0,
      "end_sec": 10.0,
      "status": "SEIZURE ALERT",
      "confidence": 0.964,
      "signal_quality_pass": 0.93,
      "quality_status": "Pass",
      "description": "Rhythmic spike-wave activity detected.",
      "highlight_range": [2.8, 7.6],
      "signals": [
        [0.12, -0.45, 0.33],
        [0.05, 0.31, -0.22],
        [-0.18, 0.22, 0.19],
        [0.09, -0.11, 0.04]
      ],
      "model_predictions": {
        "cnn": { "status": "SEIZURE ALERT", "confidence": 0.964 },
        "rf": { "status": "SEIZURE ALERT", "confidence": 0.892 }
      }
    }
  ],
  "metrics": {
    "cnn": {
      "sensitivity": 96.4,
      "false_alarm_rate": 0.3,
      "detection_delay_sec": 1.8,
      "clean_signal_pass_rate": 95.8,
      "uncertain_rate": 4.2
    },
    "rf": {
      "sensitivity": 91.8,
      "false_alarm_rate": 0.8,
      "detection_delay_sec": 3.4,
      "clean_signal_pass_rate": 95.8,
      "uncertain_rate": 4.2
    }
  }
}
```
> Flat single-segment JSON responses (without `segments`) and confidence values in `0–1` or `0–100` are also supported.

### 3. `POST /api/predict` (`application/json`)
Called when switching between `cnn` and `rf` on an uploaded recording if both predictions were not returned by `/api/analyze`.
- **Request**: `{ "recording_id": "rec_001", "segment_id": "seg_01", "model": "rf" }`
- **Response**: `{ "status": "NORMAL", "confidence": 0.912, "description": "..." }`

### 4. `GET /api/metrics` *(optional)*
Returns model evaluation metrics (`cnn` and `rf`).

### 5. `GET /api/alerts` & `POST /api/alerts` *(optional)*
Fetches or logs caregiver alerts and human review requests.

### 6. `PATCH /api/alerts/{alert_id}/review` *(optional)*
Persists clinician/caregiver review decisions (`{ "review_status", "review_note" }`).
