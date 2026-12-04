# NeuroMitra
AI-powered EEG analysis, seizure detection, 2-hour-ahead seizure forecasting & early warning (research prototype), and caregiver alert platform.

> **Research Disclaimer:** NeuroMitra is a hackathon and research prototype only. It does **not** diagnose epilepsy, replace clinical evaluation, or guarantee whether a seizure will occur.

---

## Architecture
- **Frontend (`app.py`, `components/`)**: Streamlit dashboard integrating FastAPI + Supabase operations (`Overview`, `Patients`, `EEG Monitoring`, `Caregiver Alerts`, `Model Performance`, `2-Hour Seizure Risk`) alongside preserved Stitch/HTML UI prototypes (`stitch_ui/`, `stitch_neuromitra_seizure_monitoring_dashboard/`, `frontend/`).
- **Backend (`backend/`)**: FastAPI REST API (`main.py`, `upload.py`, `prediction.py`, `patient_routes.py`, `session_routes.py`, `alert_routes.py`, `forecast_routes.py`, `early_warning_routes.py`, `signal_quality.py`, `security.py`, `supabase_client.py`) with optional local SQLite fallback (`database.py`) and notification helpers (`notifications.py`).
- **ML Pipelines (`ml/`)**:
  - **Seizure Detection**: `ml/train_all.py`, `ml/preprocessing.py`, `backend/prediction.py` (`ml/seizure_model.pkl`).
  - **2-Hour Seizure Forecasting (CSV/Session)**: `ml/forecast_labels.py`, `ml/forecast_preprocessing.py`, `ml/forecast_features.py`, `ml/train_forecasting.py`, `ml/forecast_inference.py` (`ml/models/seizure_forecasting_model.pkl`).
  - **2-Hour Early Seizure Warning (EDF)**: `ml/early_warning/` (`ml/models/early_warning.joblib`, `POST /predict-early-seizure`).
- **Database & Storage (`supabase/schema.sql`, `supabase/migrations/`)**: PostgreSQL tables (`patients`, `eeg_sessions`, `prediction_history`, `caregiver_alerts`, `model_performance_metrics`, `seizure_forecasts`) with RLS and private `eeg-uploads` Storage bucket.

---

## Setup & Installation

### Windows PowerShell
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Ubuntu WSL
```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

---

## Running the Application

1. **Start FastAPI Backend:**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
   ```
2. **Start Streamlit Frontend:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

- **Frontend:** http://localhost:8501
- **Backend:** http://127.0.0.1:8000
- **API Docs:** http://127.0.0.1:8000/docs

---

## Key API Endpoints
- `GET /`, `GET /health`, `GET /model-status`
- `POST /upload-eeg`, `GET /sessions/`, `DELETE /sessions/{session_id}`
- `POST /predict`, `GET /predictions/`
- `POST /predict-early-seizure`, `GET /early-warning/model-status`
- `GET /forecast/model-status`, `POST /forecast/predict`, `POST /forecast/upload-and-predict`, `GET /forecast/history`
- `POST /patients/`, `GET /patients/`, `GET /patients/{patient_id}`, `PUT /patients/{patient_id}`, `DELETE /patients/{patient_id}`
- `GET /alerts/`, `PATCH /alerts/{alert_id}`

---

## Running Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
