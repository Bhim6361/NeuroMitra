# NeuroMitra
AI-powered EEG analysis, seizure detection, 2-hour-ahead seizure forecasting (research prototype), and caregiver alert platform.

> **Research Disclaimer:** NeuroMitra is a hackathon and research prototype only. It does **not** diagnose epilepsy, replace clinical evaluation, or guarantee whether a seizure will occur.

---

## Architecture
- **Frontend (`app.py`, `components/`)**: Streamlit dashboard with 5 views (`Overview`, `EEG Monitoring`, `Caregiver Alerts`, `Model Performance`, `2-Hour Seizure Risk`) communicating with FastAPI exclusively via `components/api_client.py`.
- **Backend (`backend/`)**: FastAPI REST API for EEG CSV validation, preprocessing, Supabase persistence, seizure detection (`/predict`), 2-hour seizure forecasting (`/forecast/*`), and caregiver alerts (`/alerts/`).
- **ML Pipelines (`ml/`)**:
  - **Seizure Detection**: `ml/train_all.py`, `ml/preprocessing.py`, `backend/prediction.py` (`ml/seizure_model.pkl`).
  - **2-Hour Seizure Forecasting (Research Prototype)**: `ml/forecast_labels.py`, `ml/forecast_preprocessing.py`, `ml/forecast_features.py`, `ml/train_forecasting.py`, `ml/forecast_inference.py` (`ml/models/seizure_forecasting_model.pkl`).
- **Database & Storage (`supabase/schema.sql`)**: PostgreSQL tables (`eeg_sessions`, `prediction_history`, `caregiver_alerts`, `model_performance_metrics`, `seizure_forecasts`) with RLS and private `eeg-uploads` Storage bucket.

---

## Installation

### Windows Command Prompt
```cmd
python -m pip install -r requirements.txt
```

### Ubuntu WSL
```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

---

## Supabase Configuration
1. Copy `.env.example` to `.env` (never commit `.env`):
   ```cmd
   copy .env.example .env
   ```
   *(Ubuntu WSL: `cp .env.example .env`)*
2. Set `SUPABASE_URL`, `SUPABASE_KEY`, `SUPABASE_STORAGE_BUCKET=eeg-uploads`, and optional `BACKEND_API_KEY`.
3. Run `supabase/schema.sql` in the Supabase SQL Editor.

---

## Dataset Download & Model Training

To train either model on real continuous EEG data, download the **CHB-MIT Scalp EEG Database** from PhysioNet:
- URL: https://physionet.org/content/chbmit/1.0.0/
- Expected directory structure:
  ```text
  ~/NeuroMitra/physionet.org/files/chbmit/1.0.0/
    chb01/
      chb01-summary.txt
      chb01_01.edf
      ...
  ```
- Note: `.edf` loading requires `mne` (`python -m pip install mne`).

### Train Seizure Detection Model
```bash
python ml/train_all.py
```
Saves `ml/seizure_model.pkl`.

### Train & Evaluate 2-Hour Forecasting Model
```bash
python -m ml.train_forecasting --data-dir ~/NeuroMitra/physionet.org/files/chbmit/1.0.0
```
Saves `ml/models/seizure_forecasting_model.pkl` with patient-wise validation/test metrics (Sensitivity, Specificity, Precision, F1, ROC-AUC, PR-AUC, False Alarms/hr). Until this file exists, `/forecast/model-status` returns `forecast_available: false` (`status: "model_not_trained"`).

---

## Running the Application

### Windows Command Prompt (Two Terminals)
1. **Start FastAPI Backend:**
   ```cmd
   python -m uvicorn backend.main:app --reload --port 8000
   ```
2. **Start Streamlit Frontend:**
   ```cmd
   python -m streamlit run app.py
   ```

### Ubuntu WSL (Two Terminals)
1. **Activate venv & Start FastAPI:**
   ```bash
   source .venv/bin/activate
   python -m uvicorn backend.main:app --reload --port 8000
   ```
2. **Activate venv & Start Streamlit:**
   ```bash
   source .venv/bin/activate
   python -m streamlit run app.py
   ```

### URLs
- **Frontend:** http://localhost:8501
- **Backend:** http://127.0.0.1:8000
- **API documentation:** http://127.0.0.1:8000/docs

---

## Forecasting API Endpoints
- `GET /forecast/model-status` — Check whether `ml/models/seizure_forecasting_model.pkl` is trained and valid.
- `POST /forecast/predict` — Run 120-minute-ahead forecast on a stored `session_id` or raw `[channels][samples]` signal + `sampling_frequency`.
- `POST /forecast/upload-and-predict` — Upload an EEG CSV and run 120-minute-ahead forecasting.
- `GET /forecast/history` — Retrieve persisted forecast history from `seizure_forecasts`.
- `GET /forecast/{forecast_id}` — Retrieve a single forecast record.

---

## Running Automated Tests
```cmd
.venv\Scripts\python.exe -m pytest -v
```
*(Ubuntu WSL: `python -m pytest -v`)*

---

## Known Limitations
- No real `.edf` dataset or trained `.pkl` model is bundled in this repository; live inference remains disabled (`not_configured` / `model_not_trained`) until you train on real data.
- Caregiver alerts create database records (`notification_type="database_record"`) and do **not** dispatch real SMS, WhatsApp, email, or phone calls.
