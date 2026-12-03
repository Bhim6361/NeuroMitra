# NeuroMitra — Streamlit Frontend Guide (Ubuntu / WSL)

This Streamlit application reproduces the original NeuroMitra HTML/CSS/JS dashboard while keeping all original frontend files (`index.html`, `code.html`, `styles.css`, `app.js`, `css/`, `js/`, `README.md`) completely untouched.

---

## Streamlit File Structure

- `streamlit_app.py` — Main multipage entry point (`st.navigation` + `st.Page`, shared sidebar controls, top pill header, footer).
- `.streamlit/config.toml` — NeuroMitra warm-stone color palette, sidebar theme, radii, and Google Fonts (`Outfit`, `Work Sans`, `Red Hat Mono`).
- `app_pages/overview.py` — Command Center overview (segment selector, classification hero, CCv2 EEG waveform player, glowing peak cards, supporting metrics, 2-hour risk summary).
- `app_pages/eeg_monitoring.py` — Multi-channel EEG monitoring, channel statistics, and `.edf/.csv/.npy/.json/.txt` upload to FastAPI.
- `app_pages/caregiver_alerts.py` — Caregiver alert dispatch, human-in-the-loop review queue, filtering, and CSV export.
- `app_pages/model_performance.py` — Compact CNN vs Random Forest comparison cards, ECharts comparison chart, and metrics table.
- `app_pages/seizure_risk.py` — Dedicated 2-Hour Seizure Risk view (displays **`Unavailable`** until a validated 2-hour forecasting model is provided by the ML team).
- `nm_streamlit/` — Modular helpers (`demo_data.py`, `api_client.py`, `state.py`, `styles.py`, `eeg_component.py`, `ui_components.py`).
- `tests/test_streamlit_app.py` — Automated `AppTest` and unit tests.

---

## Ubuntu / WSL Setup & Run Commands

1. **Navigate to the project directory in WSL** (adjust path if stored elsewhere):
   ```bash
   cd /mnt/c/Users/USER/Desktop/neuramitra3
   ```

2. **Install Python venv support (if not already installed on Ubuntu)**:
   ```bash
   sudo apt update
   sudo apt install -y python3 python3-venv python3-pip
   ```

3. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv-streamlit
   source .venv-streamlit/bin/activate
   ```

4. **Install required dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements-streamlit.txt
   ```

5. **Run the Streamlit dashboard**:
   ```bash
   streamlit run streamlit_app.py --server.port 8501
   ```
   Open **http://localhost:8501** in your browser.

6. **Run automated tests**:
   ```bash
   python -m unittest discover -s tests -v
   ```

---

## Common WSL Troubleshooting

- **`python3 -m venv` fails (`ensurepip is not available`)**: Install `sudo apt install -y python3-venv`.
- **Browser cannot reach localhost:8501 from Windows**: Run with `--server.address 0.0.0.0` or `127.0.0.1` and ensure no other process is listening on port `8501` (`ss -tulpn | grep 8501`).
- **Fonts or icons don't load offline**: Ensure internet access in WSL for Google Fonts, or remove external font URLs in `.streamlit/config.toml` to fall back to system fonts.
- **FastAPI connection refused (`http://localhost:8000`)**: If FastAPI is running on Windows while Streamlit runs in WSL (or vice versa), use the Windows host IP (`ip route | grep default`) or run both inside WSL.
