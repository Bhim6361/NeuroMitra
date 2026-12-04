# NeuroMitra

**Team TechNova** · AI in Healthcare  
AI-powered EEG Seizure Detection and Caregiver Alert System.

> **Research & Demonstration Notice:** NeuroMitra is a research prototype. It does **not** diagnose epilepsy or replace clinical judgement. Simulated demo metrics and notifications are clearly labelled until a trained `ml/seizure_model.pkl` bundle and external notification credentials are supplied.

## Project Structure

- `app.py` — Main 9-page Streamlit Clinical Dashboard (`Overview`, `Live EEG Monitor`, `2 Hours Before Detection`, `Performance & Evaluation`, `Model Insights`, `Signal Quality Review`, `Alerts & Caregiver`, `Data & Pipeline`, `Settings & About`)
- `mock_data.py` — Temporary deterministic CHB-MIT demo data provider (`get_live_windows`, `get_lopo_evaluations`, `get_rf_feature_importance`, `get_cnn_training_curves`, `get_uncertain_segments`)
- `components/` — Reusable UI kit (`ui_kit.py`, `status_cards.py`, `charts.py`, `sidebar.py`, `auth.py`, `prediction_panel.py`, `model_performance.py`, `views_primary.py`, `views_secondary.py`)
- `backend/` — FastAPI server (`main.py`), SQLite persistence (`database.py`), EEG validation/upload (`upload.py`), prediction & alert routes (`prediction.py`), signal quality (`signal_quality.py`), notification service (`notifications.py`)
- `ml/` — Training (`train_all.py`), cached GroupKFold evaluation (`eval_cached.py`, `eval_cached_output.txt`), shared EEG processor (`eeg_processor.py`), and deterministic live-demo signal generator (`live_simulation.py`)
- `stitch_neuromitra_seizure_monitoring_dashboard/` — Preserved Stitch UI prototypes & design docs
- `stitch_ui/` & `frontend/` — Preserved HTML/JS web dashboards

## Windows Setup & Execution (PowerShell / VS Code)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

The local demo account is `demo` / `neuromitra2026` (password stored as salted PBKDF2-HMAC-SHA256). Public registration is limited to Caregiver and Researcher roles. Admin accounts must be provisioned by an administrator.

*(Optional)* Run the FastAPI backend or test suite:

```powershell
uvicorn backend.main:app --reload --port 8000
python -m pytest -q
```

## Screenshot Checklist (9 Pages & Key States)

- [ ] **1. Overview** — Dark navy (`#0B1220`) & Light Glass toggle, `chb01` selected, model availability, configured threshold and consecutive-window rule, mini EEG trace, 24h illustrative timeline, Quick Action buttons.
- [ ] **2. Live EEG Monitor** — Continuously updating six-channel simulated EEG, EEG-derived demo score or trained-model probability, signal-quality gating, threshold and consecutive-window confirmation, persistent caregiver alert.
- [ ] **3a. 2 Hours Before Detection — Playing / Normal** — `T-02:00:00` countdown clock, continuous timeline with moving playhead, `300x` playback speed.
- [ ] **3b. 2 Hours Before Detection — Alert Fired** — Red edge glow, `SEIZURE ALERT` badge, `k`-consecutive window rule met, simulated caregiver notification preview & event log.
- [ ] **3c. 2 Hours Before Detection — Empty (< 2h)** — Amber warning banner showing actual 42-minute available duration.
- [ ] **3d. 2 Hours Before Detection — Error (Missing file)** — Graceful error card with recovery button.
- [ ] **4. Performance & Evaluation** — Cached report (`ml/eval_cached_output.txt`) separated from explicitly fabricated illustrative UI examples; CSV/JSON export.
- [ ] **5. Model Insights** — Top-15 RF band-power feature importance, CNN loss/accuracy curves, 4s EEG window + saliency heatmap overlay.
- [ ] **6. Signal Quality Review** — 4-category `UNCERTAIN` gallery (`Motion artefact`, `Flat channel`, `Clipping`, `High-frequency noise`), full trace drawer, `Mark as normal` / `Mark as seizure` / `Skip`, reviewed counter.
- [ ] **7. Alerts & Caregiver (Desktop + Mobile View)** — Alert history, Acknowledge button, caregiver contacts, test alert, and `390px` Caregiver Mobile View.
- [ ] **8. Data & Pipeline** — CHB-MIT dataset browser with search/filter, 5-step pipeline diagram, configuration cards, privacy notice.
- [ ] **9. Settings & About** — Threshold/k-rule/window/theme/units/demo controls, Team TechNova credits, roadmap, and limitations.

## Live EEG Demo and Safety

The **Live EEG Monitor** generates labelled Normal, Noisy, or Seizure-like synthetic EEG windows and reruns the existing feature-extraction/inference pipeline on each window. The configured score threshold, signal-quality gate, and consecutive-window rule determine whether an alert is raised. Alerts are saved in SQLite, are de-duplicated per simulation run, and can be acknowledged and inspected in **Alerts & Caregiver**.

Without `ml/seizure_model.pkl`, the display uses the explicitly labelled heuristic demonstration score—not a trained ML probability or a clinical prediction. Synthetic signal results, notifications, and illustrative dashboard metrics are not evidence of model accuracy or clinical effectiveness. Notification delivery stays in Local Demonstration Mode unless real service credentials are deliberately configured.

## Deployment

The repository includes a Docker image definition for deployment. Provide persistent storage for `/app/data` so SQLite users, analyses, and alerts survive container replacement. Do not mount or ship local EEG uploads or the development database.

```powershell
docker build -t neuromitra .
$env:NEUROMITRA_ADMIN_USERNAME = "admin"
$env:NEUROMITRA_ADMIN_PASSWORD = Read-Host "Set a unique password (12+ characters)"
docker volume create neuromitra-data
docker run --name neuromitra -p 8501:8501 `
  --env NEUROMITRA_DEMO_MODE=false `
  --env NEUROMITRA_ADMIN_USERNAME `
  --env NEUROMITRA_ADMIN_PASSWORD `
  --mount source=neuromitra-data,target=/app/data `
  neuromitra:latest
```

For a managed platform, configure the same environment variables and a persistent writable volume at `/app/data`. Set `NEUROMITRA_DEMO_MODE=false`, configure a unique Admin password through the platform's secret manager, and add notification credentials only when authorized. Never put secrets in source control. The app is deployable as a Streamlit app, but external hosting must be linked to the GitHub repository and provisioned separately.

**Deployment limitation:** no hosting account or deployment credentials are configured in this workspace, so this work prepares the project but does not publish it. After deployment, verify the provider's health check and the public URL before sharing it.

## 90-Second Hackathon Demo Script

1. **0:00–0:15 — Login & Overview:** Sign in, select a patient, and review the clearly labelled demonstration state and available EEG-driven simulation.
2. **0:15–0:40 — Live EEG Monitor:** Select **Seizure-like**, start the continuous synthetic stream, and observe the EEG-derived demo score, signal-quality gate, and configured consecutive-window confirmation. This is not a clinical detection demonstration.
3. **0:40–0:55 — Caregiver Alerts:** Open the generated simulated alert, review patient/event/score/quality/delivery details, acknowledge it, and revisit its history.
5. **0:55–1:05 — Performance & Evaluation:** Review the cached report (`ml/eval_cached_output.txt`) separately from the explicitly fabricated illustrative demo rows and curves.
6. **1:05–1:18 — Uncertain Review:** Open **Signal Quality Review** to show how motion artefact, flat channels, clipping, and high-frequency noise are gated as `UNCERTAIN` and routed for human review; click **Mark as normal** to update the reviewed counter.
7. **1:18–1:30 — Caregiver Mobile View:** Open **Alerts & Caregiver** and switch to **Mobile Caregiver View (390px)** to show the responsive status card, acknowledge button, and simulated contact action.


