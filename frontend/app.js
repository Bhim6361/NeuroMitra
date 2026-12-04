/* ==========================================================================
   NeuroMitra Command Center — Frontend Application Logic
   - Pure Vanilla JS (no build step required)
   - Integrates with Python FastAPI REST endpoints when available
   - Falls back cleanly to clearly labeled CHB-MIT Demo Data when offline
   ========================================================================== */

'use strict';

// ---------------------------------------------------------------------------
// 1. Configuration & Demo Datasets
// ---------------------------------------------------------------------------

const STORAGE_API_KEY = 'neuromitra_api_base_url';
const DEFAULT_API_BASE = 'http://localhost:8000';
const PLAYBACK_SPEEDS = [0.5, 1, 2];

// ===========================================================================
// [BACKEND PLACEHOLDERS] — Update these endpoints & response field names
// once your teammates finalize the FastAPI routes and JSON schemas.
// ===========================================================================
const API_ENDPOINTS = {
  health: '/api/health',                                 // GET  -> { status, service, models }
  riskForecast: '/api/risk-forecast',                    // GET  -> 2-hour experimental risk score & freshness
  analyze: '/api/analyze',                               // POST -> multipart/form-data (file, model, patient_id)
  predict: '/api/predict',                               // POST -> JSON ({ recording_id, segment_id, model })
  metrics: '/api/metrics',                               // GET  -> { cnn: {...}, rf: {...} }
  alerts: '/api/alerts',                                 // GET / POST -> caregiver alert history & dispatch
  reviewAlert: (id) => `/api/alerts/${encodeURIComponent(id)}/review` // PATCH -> { review_status, review_note }
};

// Configuration for the "Experimental seizure-risk forecast — next 2 hours" panel
const RISK_FORECAST_CONFIG = {
  defaultHorizonHours: 2,   // Forecast horizon: 2 hours
  staleThresholdSec: 300,   // EEG older than 5 minutes (300s) is flagged as STALE DATA
  refreshIntervalMs: 30000  // Auto-refresh interval when backend is connected
};

const RISK_FIELD_PLACEHOLDERS = {
  riskScore: 'risk_score',                     // Expected: 0..1 or 0..100
  status: 'status',                            // Expected: 'Low risk' | 'Moderate risk' | 'Risk elevated'
  seizureDetected: 'seizure_detected',         // Optional explicit boolean from backend (true only when detected)
  predictionTimestamp: 'prediction_timestamp', // Expected: ISO-8601 string or epoch ms
  eegTimestamp: 'eeg_timestamp',               // Expected: ISO-8601 string of latest EEG sample
  dataAgeSec: 'data_age_sec',                  // Optional numeric age of EEG data in seconds
  isStale: 'is_stale',                         // Optional boolean flag from backend
  horizonHours: 'horizon_hours',               // Expected: 2 (or horizon_minutes: 120)
  modelName: 'model_name',                     // Optional model label
  summary: 'summary'                           // Optional short explanation string
};

const API_FIELD_PLACEHOLDERS = {
  // Recording-level response keys
  recordingId: 'recording_id',
  filename: 'filename',
  patientId: 'patient_id',
  samplingRateHz: 'sampling_rate_hz',
  durationSec: 'duration_sec',
  channels: 'channels',
  activeModel: 'active_model',
  segments: 'segments',
  metrics: 'metrics',

  // Segment-level response keys
  segmentId: 'segment_id',
  label: 'label',
  windowLabel: 'window_label',
  startSec: 'start_sec',
  endSec: 'end_sec',
  status: 'status',                 // Expected: 'NORMAL' | 'SEIZURE ALERT' | 'UNCERTAIN'
  confidence: 'confidence',         // Expected: 0..1 or 0..100
  signalQualityPass: 'signal_quality_pass',
  qualityStatus: 'quality_status',
  description: 'description',
  highlightRange: 'highlight_range', // Expected: [startSec, endSec] or null
  signals: 'signals',               // Expected: [[ch1...], [ch2...]] or { chName: [...] }
  modelPredictions: 'model_predictions'
};

const DEMO_CHANNELS = ['Fp1-F7', 'F7-T7', 'T7-P7', 'P7-O1'];

const DEMO_SEGMENTS = {
  normal: {
    id: 'demo_normal',
    name: 'Segment #01 · Baseline',
    shortLabel: 'Normal',
    status: 'NORMAL',
    desc: 'No seizure pattern detected. Clean interictal resting alpha/beta rhythm.',
    signalGate: '96.5% Pass',
    windowLabel: '00:00–00:10s',
    durationSec: 10.0,
    samplingRateHz: 256,
    highlightRange: null,
    channels: DEMO_CHANNELS,
    modelPredictions: {
      rf: { status: 'NORMAL', confidence: 0.921, actionLabel: 'Test Caregiver Alert' },
      cnn: { status: 'NORMAL', confidence: 0.978, actionLabel: 'Test Caregiver Alert' }
    }
  },
  seizure: {
    id: 'demo_seizure',
    name: 'Segment #02 · Ictal Onset',
    shortLabel: 'Seizure',
    status: 'SEIZURE ALERT',
    desc: 'Rhythmic 3 Hz spike-wave burst detected across Fp1-F7 and T7-P7.',
    signalGate: '93.0% Pass',
    windowLabel: '00:10–00:20s',
    durationSec: 10.0,
    samplingRateHz: 256,
    highlightRange: [2.8, 7.6],
    channels: DEMO_CHANNELS,
    modelPredictions: {
      rf: { status: 'SEIZURE ALERT', confidence: 0.892, actionLabel: 'Notify Caregiver' },
      cnn: { status: 'SEIZURE ALERT', confidence: 0.964, actionLabel: 'Notify Caregiver' }
    }
  },
  uncertain: {
    id: 'demo_uncertain',
    name: 'Segment #03 · Artefact',
    shortLabel: 'Uncertain',
    status: 'UNCERTAIN',
    desc: 'Poor or noisy signal detected. Prediction gated; human review requested.',
    signalGate: '38.0% Low',
    windowLabel: '00:20–00:30s',
    durationSec: 10.0,
    samplingRateHz: 256,
    highlightRange: [1.8, 7.4],
    channels: DEMO_CHANNELS,
    modelPredictions: {
      rf: { status: 'UNCERTAIN', confidence: 0.41, actionLabel: 'Request Human Review' },
      cnn: { status: 'UNCERTAIN', confidence: 0.445, actionLabel: 'Request Human Review' }
    }
  }
};

const DEMO_MODELS = {
  rf: {
    label: 'Random Forest',
    sensitivity: 91.8,
    sensitivitySub: 'Interpretable baseline',
    cleanPassRate: 95.8,
    falseAlarmSub: '0.8 false alarms / hr',
    delaySec: 3.4,
    delayDiff: 'Baseline',
    uncertainRate: 4.2,
    tag: 'Holdout test'
  },
  cnn: {
    label: 'Compact CNN',
    sensitivity: 96.4,
    sensitivitySub: '+4.6% vs Random Forest',
    cleanPassRate: 95.8,
    falseAlarmSub: '0.3 false alarms / hr',
    delaySec: 1.8,
    delayDiff: '↗ 1.6s faster',
    uncertainRate: 4.2,
    tag: 'Holdout test'
  }
};

// Mock 2-hour experimental risk forecasts used ONLY when the backend API is unavailable
const DEMO_RISK_FORECASTS = {
  normal: {
    riskScore: 14,
    status: 'Low risk',
    dataAgeSec: 12,
    summary: 'Demo data only: baseline interictal trends indicate low 2-hour risk.'
  },
  seizure: {
    riskScore: 78,
    status: 'Risk elevated',
    dataAgeSec: 8,
    summary: 'Demo data only: Risk elevated (forecast for next 2 hours) — not a confirmed seizure.'
  },
  uncertain: {
    riskScore: 46,
    status: 'Moderate risk',
    dataAgeSec: 420, // 7 minutes old -> demonstrates Stale Data state in Demo Mode
    summary: 'Demo data only: recent EEG contains artifacts and is older than 5 minutes (stale data).'
  }
};

// ---------------------------------------------------------------------------
// 2. Application State
// ---------------------------------------------------------------------------

const state = {
  apiBaseUrl: loadSavedApiUrl(),
  backendConnected: false,
  backendChecking: false,
  mode: 'demo', // 'demo' | 'backend'
  currentModel: 'cnn', // 'cnn' | 'rf'
  currentDemoKey: 'seizure',
  backendRecording: null, // normalized response from POST /api/analyze
  currentBackendSegmentIndex: 0,
  backendMetrics: null, // optional metrics returned from backend
  selectedFile: null,
  isUploading: false,

  // Experimental 2-Hour Seizure Risk Forecast state
  risk: {
    statusState: 'offline', // 'loading' | 'ready' | 'offline' | 'stale' | 'error'
    isDemo: true,
    riskScore: 78,
    riskStatus: 'Risk elevated',
    seizureDetected: false,
    predictionTimestamp: null,
    eegTimestamp: null,
    dataAgeSec: 8,
    isStale: false,
    horizonHours: RISK_FORECAST_CONFIG.defaultHorizonHours,
    modelLabel: 'Demo forecast model',
    summary: 'Demo data only: Risk elevated (forecast for next 2 hours) — not a confirmed seizure.',
    errorMessage: null
  },

  // Playback state
  playhead: 4.2,
  isPlaying: true,
  playbackSpeedIndex: 1, // 1x
  lastFrameTime: null,
  hoverInfo: null,

  // Alert Log & Human Review state
  logFilter: 'all',
  activeReviewAlertId: null,
  alerts: [
    {
      id: 'local_seed_1',
      backendId: null,
      time: '07:01:12',
      segmentName: 'Segment #02 · Ictal Onset',
      source: 'Demo Preset',
      model: 'Compact CNN',
      status: 'SEIZURE ALERT',
      confidenceText: '96.4%',
      action: 'Caregiver SMS & push alert dispatched',
      reviewState: 'Pending Review',
      reviewNote: ''
    }
  ],
  toastTimer: null
};

// ---------------------------------------------------------------------------
// 3. Utility & Formatting Helpers
// ---------------------------------------------------------------------------

function loadSavedApiUrl() {
  try {
    const saved = localStorage.getItem(STORAGE_API_KEY);
    return saved ? saved.replace(/\/+$/, '') : DEFAULT_API_BASE;
  } catch (_) {
    return DEFAULT_API_BASE;
  }
}

function saveApiUrl(url) {
  const cleaned = (url || DEFAULT_API_BASE).trim().replace(/\/+$/, '');
  state.apiBaseUrl = cleaned || DEFAULT_API_BASE;
  try {
    localStorage.setItem(STORAGE_API_KEY, state.apiBaseUrl);
  } catch (_) {
    // Ignore storage quota errors in restricted environments
  }
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatConfidencePercent(value) {
  if (typeof value !== 'number' || Number.isNaN(value)) return null;
  const pct = value <= 1 ? value * 100 : value;
  return pct.toFixed(1) + '%';
}

function normalizeStatusLabel(rawStatus) {
  const upper = String(rawStatus || 'UNCERTAIN').trim().toUpperCase();
  if (upper.includes('SEIZURE') || upper === 'ICTAL' || upper === 'ALERT' || upper === '1') {
    return 'SEIZURE ALERT';
  }
  if (upper.includes('NORMAL') || upper === 'NON_SEIZURE' || upper === 'INTERICTAL' || upper === '0') {
    return 'NORMAL';
  }
  return 'UNCERTAIN';
}

function getStatusVisuals(status) {
  const normalized = normalizeStatusLabel(status);
  if (normalized === 'SEIZURE ALERT') {
    return {
      status: 'SEIZURE ALERT',
      textColor: 'text-alert-crimson',
      pillClass: 'bg-alert-tint text-on-alert-tint',
      waveColor: '#991B1B',
      bandColor: 'rgba(185, 28, 28, 0.09)',
      defaultAction: 'Notify Caregiver'
    };
  }
  if (normalized === 'NORMAL') {
    return {
      status: 'NORMAL',
      textColor: 'text-forest',
      pillClass: 'bg-forest-tint text-on-forest-tint',
      waveColor: '#0D5C4B',
      bandColor: null,
      defaultAction: 'Test Caregiver Alert'
    };
  }
  return {
    status: 'UNCERTAIN',
    textColor: 'text-warn-amber',
    pillClass: 'bg-warn-tint text-on-warn-tint',
    waveColor: '#92400E',
    bandColor: 'rgba(180, 83, 9, 0.09)',
    defaultAction: 'Request Human Review'
  };
}

function formatBytes(bytes) {
  if (!bytes || bytes < 1024) return (bytes || 0) + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
}

function getActiveSegmentData() {
  if (state.mode === 'backend' && state.backendRecording && state.backendRecording.segments.length > 0) {
    const seg = state.backendRecording.segments[state.currentBackendSegmentIndex] || state.backendRecording.segments[0];
    const pred = seg.modelPredictions[state.currentModel] || seg.fallbackPrediction;
    const visuals = getStatusVisuals(pred.status);
    const confPct = formatConfidencePercent(pred.confidence);
    const confSuffix = visuals.status === 'UNCERTAIN' ? ' gated' : ' conf';

    return {
      isDemo: false,
      id: seg.id,
      recordingId: state.backendRecording.recordingId,
      name: seg.label,
      sourceTag: state.backendRecording.filename || 'Backend Recording',
      status: visuals.status,
      statusColor: visuals.textColor,
      pillClass: visuals.pillClass,
      waveColor: visuals.waveColor,
      bandColor: visuals.bandColor,
      confidenceText: confPct ? confPct + confSuffix : 'N/A',
      confidenceRaw: pred.confidence,
      desc: seg.description,
      actionLabel: visuals.defaultAction,
      signalGate: seg.signalGateLabel,
      windowLabel: seg.windowLabel,
      durationSec: seg.durationSec,
      samplingRateHz: seg.samplingRateHz,
      channels: seg.channels,
      signals: seg.signals,
      highlightRange: seg.highlightRange
    };
  }

  const demo = DEMO_SEGMENTS[state.currentDemoKey];
  const pred = demo.modelPredictions[state.currentModel];
  const visuals = getStatusVisuals(pred.status);
  const confPct = formatConfidencePercent(pred.confidence);
  const confSuffix = visuals.status === 'UNCERTAIN' ? ' gated' : ' conf';

  return {
    isDemo: true,
    id: demo.id,
    recordingId: null,
    name: demo.name,
    sourceTag: 'Demo Preset',
    status: visuals.status,
    statusColor: visuals.textColor,
    pillClass: visuals.pillClass,
    waveColor: visuals.waveColor,
    bandColor: visuals.bandColor,
    confidenceText: confPct + confSuffix,
    confidenceRaw: pred.confidence,
    desc: demo.desc,
    actionLabel: pred.actionLabel,
    signalGate: demo.signalGate,
    windowLabel: demo.windowLabel,
    durationSec: demo.durationSec,
    samplingRateHz: demo.samplingRateHz,
    channels: demo.channels,
    signals: null,
    highlightRange: demo.highlightRange
  };
}

// ---------------------------------------------------------------------------
// 4. Backend API Integration & Response Normalization
// ---------------------------------------------------------------------------

async function apiFetchJson(path, options = {}, timeoutMs = 15000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(state.apiBaseUrl + path, {
      ...options,
      signal: controller.signal
    });
    const contentType = response.headers.get('content-type') || '';
    const data = contentType.includes('application/json') ? await response.json() : await response.text();
    if (!response.ok) {
      const detail = typeof data === 'object' && data !== null ? (data.detail || data.message || JSON.stringify(data)) : String(data);
      throw new Error(`HTTP ${response.status}: ${detail || response.statusText}`);
    }
    return data;
  } finally {
    clearTimeout(timer);
  }
}

async function checkBackendHealth(showFeedback = false) {
  state.backendChecking = true;
  renderConnectionStatus();

  try {
    const health = await apiFetchJson(API_ENDPOINTS.health, { method: 'GET' }, 4000);
    state.backendConnected = true;
    state.backendChecking = false;
    renderConnectionStatus();

    const modalDetail = document.getElementById('modal-connection-detail');
    if (modalDetail) {
      modalDetail.textContent = `Connected (${health.service || 'FastAPI'} · ${health.status || 'ok'})`;
      modalDetail.className = 'font-body text-body-sm text-forest';
    }

    // Try loading backend metrics, alert history, and 2-hour risk forecast
    fetchBackendMetrics();
    fetchBackendAlerts();
    refreshRiskForecast(false);

    if (showFeedback) {
      showToast('Backend Connected', `Connected to FastAPI at ${state.apiBaseUrl}`, 'cloud_done');
      hideStatusBanner();
    }
    return true;
  } catch (err) {
    state.backendConnected = false;
    state.backendChecking = false;
    renderConnectionStatus();
    if (state.mode === 'demo') {
      applyDemoRiskForecast();
      renderRiskPanel();
    } else {
      state.risk.statusState = 'offline';
      state.risk.errorMessage = 'Backend went offline before forecast could refresh.';
      renderRiskPanel();
    }

    const modalDetail = document.getElementById('modal-connection-detail');
    if (modalDetail) {
      modalDetail.textContent = `Offline (${err.name === 'AbortError' ? 'Timeout' : err.message})`;
      modalDetail.className = 'font-body text-body-sm text-warn-amber';
    }

    if (showFeedback) {
      showStatusBanner(
        'warn',
        'Backend API Offline — Using Demo Mode',
        `Could not reach ${state.apiBaseUrl}${API_ENDPOINTS.health} (${err.message}). Start the FastAPI server or inspect Demo Presets.`
      );
    }
    return false;
  }
}

async function fetchBackendMetrics() {
  if (!state.backendConnected) return;
  try {
    const data = await apiFetchJson(API_ENDPOINTS.metrics, { method: 'GET' }, 4000);
    if (data && (data.cnn || data.rf)) {
      state.backendMetrics = data;
      renderMetrics();
    }
  } catch (_) {
    // Optional endpoint; keep default metrics if not provided
  }
}

async function fetchBackendAlerts() {
  if (!state.backendConnected) return;
  try {
    const data = await apiFetchJson(API_ENDPOINTS.alerts, { method: 'GET' }, 4000);
    const list = Array.isArray(data) ? data : (Array.isArray(data?.alerts) ? data.alerts : null);
    if (!list) return;

    if (list.length > 0) {
      state.alerts = list.map((item, idx) => ({
        id: 'api_' + (item.id ?? item.alert_id ?? idx),
        backendId: item.id ?? item.alert_id ?? null,
        time: item.timestamp ? String(item.timestamp).slice(11, 19) || String(item.timestamp) : (item.time || '--:--:--'),
        segmentName: item.segment_name || item.segment_id || 'EEG Segment',
        source: item.filename || item.recording_id || 'Backend API',
        model: item.model === 'rf' ? 'Random Forest' : (item.model === 'cnn' ? 'Compact CNN' : (item.model || 'Compact CNN')),
        status: normalizeStatusLabel(item.status),
        confidenceText: formatConfidencePercent(item.confidence) || '—',
        action: item.message || item.action || 'Caregiver alert logged',
        reviewState: item.review_status || 'Pending Review',
        reviewNote: item.review_note || ''
      }));
      renderAlertLog();
    }
  } catch (_) {
    // Optional endpoint; keep local session log if /api/alerts is not implemented
  }
}

function normalizeSegment(raw, index, rootDefaults) {
  const F = API_FIELD_PLACEHOLDERS;
  const samplingRateHz = Number(raw[F.samplingRateHz] || rootDefaults.samplingRateHz || 256);
  const channels = Array.isArray(raw[F.channels]) && raw[F.channels].length > 0
    ? raw[F.channels]
    : rootDefaults.channels;

  // Accept 2D array [[...]], 1D array [...], or channel-keyed object { "Fp1-F7": [...] }
  const rawSignals = raw[F.signals] ?? raw.eeg_data;
  let signals = [];
  let inferredChannels = channels;
  if (Array.isArray(rawSignals) && rawSignals.length > 0) {
    signals = Array.isArray(rawSignals[0]) ? rawSignals : [rawSignals];
  } else if (rawSignals && typeof rawSignals === 'object' && !Array.isArray(rawSignals)) {
    const keys = Object.keys(rawSignals).filter((k) => Array.isArray(rawSignals[k]));
    if (keys.length > 0) {
      inferredChannels = keys;
      signals = keys.map((k) => rawSignals[k]);
    }
  }

  const sampleCount = signals[0] ? signals[0].length : 0;
  const inferredDuration = sampleCount > 0 ? sampleCount / samplingRateHz : 10.0;
  const startSec = typeof raw[F.startSec] === 'number' ? raw[F.startSec] : index * 10;
  const durationSec = Number(raw[F.durationSec] || (typeof raw[F.endSec] === 'number' ? raw[F.endSec] - startSec : 0) || rootDefaults.durationSec || inferredDuration || 10.0);
  const endSec = typeof raw[F.endSec] === 'number' ? raw[F.endSec] : startSec + durationSec;

  const modelPredictions = {};
  const rawModelPreds = raw[F.modelPredictions];
  if (rawModelPreds && typeof rawModelPreds === 'object') {
    for (const key of ['cnn', 'rf']) {
      if (rawModelPreds[key]) {
        modelPredictions[key] = {
          status: normalizeStatusLabel(rawModelPreds[key][F.status]),
          confidence: Number(rawModelPreds[key][F.confidence])
        };
      }
    }
  }

  const activeModel = raw.model || rootDefaults.activeModel || state.currentModel;
  const fallbackPrediction = {
    status: normalizeStatusLabel(raw[F.status] || raw.prediction || raw[F.label]),
    confidence: Number(raw[F.confidence] ?? raw.probability ?? raw.score)
  };
  if (!modelPredictions[activeModel] && !Number.isNaN(fallbackPrediction.confidence)) {
    modelPredictions[activeModel] = fallbackPrediction;
  }

  let signalGateLabel = 'N/A';
  if (typeof raw[F.signalQualityPass] === 'number') {
    const pct = raw[F.signalQualityPass] <= 1 ? raw[F.signalQualityPass] * 100 : raw[F.signalQualityPass];
    const tag = raw[F.qualityStatus] || (pct >= 70 ? 'Pass' : 'Low');
    signalGateLabel = `${pct.toFixed(1)}% ${tag}`;
  } else if (raw[F.qualityStatus]) {
    signalGateLabel = String(raw[F.qualityStatus]);
  }

  const formatMmSs = (sec) => {
    const mins = Math.floor(sec / 60);
    const secs = Math.floor(sec % 60);
    return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  };

  return {
    id: raw[F.segmentId] || `seg_${index + 1}`,
    label: raw[F.label] || `Segment #${String(index + 1).padStart(2, '0')}`,
    windowLabel: raw[F.windowLabel] || `${formatMmSs(startSec)}–${formatMmSs(endSec)}s`,
    durationSec: Math.max(durationSec, 1),
    samplingRateHz,
    channels: inferredChannels.slice(0, Math.max(signals.length, inferredChannels.length)),
    signals,
    highlightRange: Array.isArray(raw[F.highlightRange]) && raw[F.highlightRange].length === 2 ? raw[F.highlightRange] : null,
    description: raw[F.description] || `Model inference completed for ${raw[F.segmentId] || 'segment ' + (index + 1)}.`,
    signalGateLabel,
    modelPredictions,
    fallbackPrediction
  };
}

function normalizeAnalysisResponse(data, fallbackFilename) {
  const F = API_FIELD_PLACEHOLDERS;
  const channels = Array.isArray(data[F.channels]) && data[F.channels].length > 0 ? data[F.channels] : DEMO_CHANNELS;
  const rootDefaults = {
    samplingRateHz: Number(data[F.samplingRateHz] || 256),
    durationSec: Number(data[F.durationSec] || 0),
    channels,
    activeModel: data[F.activeModel] || state.currentModel
  };

  const rawSegments = Array.isArray(data[F.segments]) && data[F.segments].length > 0 ? data[F.segments] : [data];
  const segments = rawSegments.map((seg, i) => normalizeSegment(seg, i, rootDefaults));

  return {
    recordingId: data[F.recordingId] || ('rec_' + Date.now()),
    filename: data[F.filename] || fallbackFilename || 'uploaded_eeg',
    patientId: data[F.patientId] || 'chb01',
    activeModel: rootDefaults.activeModel,
    segments,
    metrics: data[F.metrics] || null
  };
}

// ---------------------------------------------------------------------------
// 5. File Upload & Backend Inference
// ---------------------------------------------------------------------------

function handleSelectedFile(file) {
  if (!file) return;
  const allowed = ['.edf', '.csv', '.npy', '.json', '.txt'];
  const lower = file.name.toLowerCase();
  const isValid = allowed.some((ext) => lower.endsWith(ext));

  if (!isValid) {
    showStatusBanner('error', 'Unsupported File Type', `Please choose a valid EEG recording (${allowed.join(', ')}).`);
    return;
  }

  state.selectedFile = file;
  document.getElementById('dropzone-filename').textContent = file.name;
  document.getElementById('dropzone-meta').textContent = `${formatBytes(file.size)} · Ready to send to FastAPI`;
  document.getElementById('btn-clear-file').classList.remove('hidden');
  hideStatusBanner();
}

function clearSelectedFile() {
  state.selectedFile = null;
  document.getElementById('eeg-file-input').value = '';
  document.getElementById('dropzone-filename').textContent = 'Drag & drop an EEG recording here';
  document.getElementById('dropzone-meta').textContent = 'Supports CHB-MIT .edf, multi-channel .csv, .npy, or .json';
  document.getElementById('btn-clear-file').classList.add('hidden');
}

function setUploadingState(isLoading) {
  state.isUploading = isLoading;
  const btn = document.getElementById('btn-analyze-file');
  const icon = document.getElementById('analyze-btn-icon');
  const label = document.getElementById('analyze-btn-label');

  btn.disabled = isLoading;
  if (isLoading) {
    icon.textContent = 'progress_activity';
    icon.classList.add('spin-icon');
    label.textContent = 'Analyzing...';
  } else {
    icon.textContent = 'play_circle';
    icon.classList.remove('spin-icon');
    label.textContent = 'Analyze EEG';
  }
}

async function uploadAndAnalyze() {
  if (!state.selectedFile) {
    showStatusBanner('warn', 'No EEG File Selected', 'Browse or drag-and-drop an EEG file (.edf, .csv, .npy, .json) before analyzing.');
    return;
  }

  // Re-verify backend availability first so we never fake predictions
  if (!state.backendConnected) {
    const alive = await checkBackendHealth(false);
    if (!alive) {
      showStatusBanner(
        'error',
        'Backend Not Connected',
        `Cannot analyze "${state.selectedFile.name}" because FastAPI is unreachable at ${state.apiBaseUrl}. Start the Python backend server and try again.`
      );
      return;
    }
  }

  setUploadingState(true);
  showStatusBanner('loading', 'Running EEG Analysis...', `Uploading ${state.selectedFile.name} to ${state.apiBaseUrl}${API_ENDPOINTS.analyze} (${DEMO_MODELS[state.currentModel].label}).`);

  try {
    const formData = new FormData();
    formData.append('file', state.selectedFile);
    formData.append('model', state.currentModel);
    const patientId = document.getElementById('patient-id-input').value.trim();
    if (patientId) formData.append('patient_id', patientId);

    const rawResponse = await apiFetchJson(API_ENDPOINTS.analyze, {
      method: 'POST',
      body: formData
    }, 60000);

    const normalized = normalizeAnalysisResponse(rawResponse, state.selectedFile.name);
    state.backendRecording = normalized;
    state.currentBackendSegmentIndex = 0;
    state.mode = 'backend';

    if (normalized.metrics) {
      state.backendMetrics = normalized.metrics;
    }

    if (rawResponse && rawResponse.risk_forecast) {
      applyBackendRiskForecast(rawResponse.risk_forecast);
    } else {
      refreshRiskForecast(false);
    }

    const activeSeg = getActiveSegmentData();
    state.playhead = 0;

    hideStatusBanner();
    renderAll();
    replayPeakAnimations();

    // Auto-log seizure alerts returned from real backend analysis
    if (activeSeg.status === 'SEIZURE ALERT') {
      addAlertEntry({
        backendId: null,
        segmentName: activeSeg.name,
        source: normalized.filename,
        model: DEMO_MODELS[state.currentModel].label,
        status: activeSeg.status,
        confidenceText: formatConfidencePercent(activeSeg.confidenceRaw) || '—',
        action: 'Auto-flagged by backend inference',
        reviewState: 'Pending Review'
      });
    }

    showToast('Analysis Complete', `${normalized.filename} classified as ${activeSeg.status}.`, 'neurology');
  } catch (err) {
    showStatusBanner('error', 'EEG Analysis Failed', `Backend returned an error: ${err.message}`);
  } finally {
    setUploadingState(false);
  }
}

// ---------------------------------------------------------------------------
// 6. Model & Segment Switching
// ---------------------------------------------------------------------------

function selectDemoSegment(key) {
  state.mode = 'demo';
  state.currentDemoKey = key;
  state.playhead = key === 'seizure' ? 4.2 : 0;
  if (!state.backendConnected) {
    applyDemoRiskForecast();
  }
  renderAll();
}

function selectBackendSegment(index) {
  if (!state.backendRecording) return;
  state.mode = 'backend';
  state.currentBackendSegmentIndex = index;
  state.playhead = 0;
  renderAll();
}

function switchToDemoMode() {
  state.mode = 'demo';
  state.playhead = state.currentDemoKey === 'seizure' ? 4.2 : 0;
  if (!state.backendConnected) {
    applyDemoRiskForecast();
  }
  hideStatusBanner();
  renderAll();
  replayPeakAnimations();
}

function cycleSegment() {
  if (state.mode === 'backend' && state.backendRecording) {
    const total = state.backendRecording.segments.length;
    selectBackendSegment((state.currentBackendSegmentIndex + 1) % total);
    return;
  }
  const order = ['normal', 'seizure', 'uncertain'];
  selectDemoSegment(order[(order.indexOf(state.currentDemoKey) + 1) % order.length]);
}

function toggleModel() {
  const next = state.currentModel === 'cnn' ? 'rf' : 'cnn';
  setModel(next);
}

async function setModel(modelKey) {
  if (modelKey !== 'cnn' && modelKey !== 'rf') return;
  if (state.currentModel === modelKey) return;

  // In backend mode, check if we already have predictions for this model or ask /api/predict
  if (state.mode === 'backend' && state.backendRecording) {
    const seg = state.backendRecording.segments[state.currentBackendSegmentIndex];
    if (!seg.modelPredictions[modelKey]) {
      if (!state.backendConnected) {
        showStatusBanner('error', 'Backend Offline', 'Cannot switch model for uploaded recording without an active backend connection.');
        syncModelSelectUI();
        return;
      }

      showStatusBanner('loading', 'Switching Model...', `Running ${DEMO_MODELS[modelKey].label} inference on ${seg.label}...`);
      try {
        const res = await apiFetchJson(API_ENDPOINTS.predict, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            recording_id: state.backendRecording.recordingId,
            segment_id: seg.id,
            model: modelKey
          })
        }, 20000);

        const F = API_FIELD_PLACEHOLDERS;
        seg.modelPredictions[modelKey] = {
          status: normalizeStatusLabel(res[F.status] || res.prediction),
          confidence: Number(res[F.confidence] ?? res.probability)
        };
        if (res[F.description]) seg.description = res[F.description];
        if (res[F.metrics]) state.backendMetrics = res[F.metrics];
        hideStatusBanner();
      } catch (err) {
        showStatusBanner('error', 'Model Switch Failed', `Could not run ${DEMO_MODELS[modelKey].label} via ${API_ENDPOINTS.predict}: ${err.message}`);
        syncModelSelectUI();
        return;
      }
    }
  }

  state.currentModel = modelKey;
  if (!state.backendConnected) {
    state.risk.modelLabel = `Demo (${DEMO_MODELS[modelKey].label})`;
  } else {
    refreshRiskForecast(false);
  }
  renderAll();
  replayPeakAnimations();
}

function syncModelSelectUI() {
  const select = document.getElementById('upload-model-select');
  if (select) select.value = state.currentModel;
}

// ---------------------------------------------------------------------------
// 7. Rendering UI State & Metrics
// ---------------------------------------------------------------------------

function renderConnectionStatus() {
  const dot = document.getElementById('api-status-dot');
  const label = document.getElementById('api-status-label');

  if (state.backendChecking) {
    dot.className = 'w-2 h-2 rounded-pill bg-ink-muted animate-pulse shrink-0';
    label.textContent = 'Checking API...';
  } else if (state.backendConnected) {
    dot.className = 'w-2 h-2 rounded-pill bg-forest shrink-0';
    label.textContent = 'Live API';
  } else {
    dot.className = 'w-2 h-2 rounded-pill bg-warn-amber shrink-0';
    label.textContent = 'Demo Mode';
  }
}

function renderSegmentButtons() {
  const container = document.getElementById('segment-selector-group');
  const backBtn = document.getElementById('btn-back-to-demo');

  if (state.mode === 'backend' && state.backendRecording) {
    backBtn.classList.remove('hidden');
    container.innerHTML = '';
    state.backendRecording.segments.forEach((seg, idx) => {
      const active = idx === state.currentBackendSegmentIndex;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.onclick = () => selectBackendSegment(idx);
      btn.className = active
        ? 'px-3.5 py-1.5 rounded-pill font-label text-label-lg bg-espresso text-on-espresso transition-colors'
        : 'px-3.5 py-1.5 rounded-pill font-label text-label-lg text-ink-muted hover:text-ink transition-colors';
      btn.textContent = seg.label.length > 16 ? `Seg #${String(idx + 1).padStart(2, '0')}` : seg.label;
      container.appendChild(btn);
    });
    return;
  }

  backBtn.classList.add('hidden');
  container.innerHTML = '';
  ['normal', 'seizure', 'uncertain'].forEach((key) => {
    const active = key === state.currentDemoKey;
    const btn = document.createElement('button');
    btn.id = 'seg-btn-' + key;
    btn.type = 'button';
    btn.onclick = () => selectDemoSegment(key);
    btn.className = active
      ? 'px-3.5 sm:px-4 py-1.5 rounded-pill font-label text-label-lg bg-espresso text-on-espresso transition-colors'
      : 'px-3.5 sm:px-4 py-1.5 rounded-pill font-label text-label-lg text-ink-muted hover:text-ink transition-colors';
    btn.textContent = DEMO_SEGMENTS[key].shortLabel;
    container.appendChild(btn);
  });
}

function renderHeroAndHeader() {
  const seg = getActiveSegmentData();
  const modelMeta = DEMO_MODELS[state.currentModel];

  document.getElementById('model-pill-label').textContent = modelMeta.label;
  document.getElementById('mini-model').textContent = modelMeta.label;
  syncModelSelectUI();

  document.getElementById('header-subtitle').textContent = seg.isDemo
    ? 'CHB-MIT · chb01'
    : `${state.backendRecording.patientId} · ${state.backendRecording.filename}`;

  document.getElementById('command-prompt-text').textContent = `Inspecting ${seg.name} (${modelMeta.label})`;

  const dataBadge = document.getElementById('data-source-badge');
  if (seg.isDemo) {
    dataBadge.className = 'inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-pill bg-warn-tint text-on-warn-tint font-label text-label-sm';
    dataBadge.innerHTML = '<span class="material-symbols-outlined text-[13px]">science</span><span>DEMO DATA</span>';
  } else {
    dataBadge.className = 'inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-pill bg-forest-tint text-on-forest-tint font-label text-label-sm';
    dataBadge.innerHTML = '<span class="material-symbols-outlined text-[13px]">cloud_done</span><span>LIVE BACKEND</span>';
  }

  document.getElementById('hero-source-tag').textContent = seg.sourceTag;

  const st = document.getElementById('hero-status-text');
  st.textContent = seg.status;
  st.className = 'font-headline text-headline-lg ' + seg.statusColor;

  const cp = document.getElementById('hero-confidence-pill');
  cp.textContent = seg.confidenceText;
  cp.className = 'inline-flex items-center gap-1 px-2.5 py-0.5 rounded-pill font-label text-label-sm tabular-nums ' + seg.pillClass;

  const primaryBtn = document.getElementById('hero-primary-btn');
  if (seg.status === 'SEIZURE ALERT') {
    primaryBtn.classList.add('seizure-pulse');
  } else {
    primaryBtn.classList.remove('seizure-pulse');
  }

  document.getElementById('hero-desc').textContent = seg.desc;
  document.getElementById('hero-primary-label').textContent = seg.actionLabel;
  document.getElementById('hero-sample-rate').textContent = `${seg.samplingRateHz} Hz`;
  document.getElementById('metric-sample-badge').textContent = `${seg.samplingRateHz} Hz EEG`;

  const chPreview = seg.channels.length > 1
    ? `${seg.channels.length}-Ch Scalp EEG · ${seg.channels[0]} → ${seg.channels[seg.channels.length - 1]}`
    : `1-Ch Scalp EEG · ${seg.channels[0]}`;
  document.getElementById('eeg-channel-summary').textContent = chPreview;

  document.getElementById('mini-gate').textContent = seg.signalGate;
  document.getElementById('mini-window').textContent = seg.windowLabel;

  const scrubber = document.getElementById('eeg-scrubber');
  scrubber.max = String(seg.durationSec);
  if (state.playhead > seg.durationSec) state.playhead = 0;
  scrubber.value = state.playhead.toFixed(2);
  updatePlayheadReadout(seg.durationSec);
}

function getActiveMetrics() {
  const base = DEMO_MODELS[state.currentModel];
  const backendM = state.backendMetrics ? state.backendMetrics[state.currentModel] : null;
  if (!backendM) {
    return {
      isBackend: false,
      label: base.label,
      tag: base.tag,
      sensitivity: base.sensitivity,
      sensitivitySub: base.sensitivitySub,
      cleanPassRate: base.cleanPassRate,
      falseAlarmSub: base.falseAlarmSub,
      delaySec: base.delaySec,
      delayDiff: base.delayDiff,
      uncertainRate: base.uncertainRate
    };
  }

  const sens = Number(backendM.sensitivity ?? base.sensitivity);
  const far = backendM.false_alarm_rate ?? null;
  const delay = Number(backendM.detection_delay_sec ?? base.delaySec);
  const passRate = Number(backendM.clean_signal_pass_rate ?? base.cleanPassRate);
  const uncRate = Number(backendM.uncertain_rate ?? base.uncertainRate);

  return {
    isBackend: true,
    label: base.label,
    tag: 'Backend eval',
    sensitivity: sens,
    sensitivitySub: backendM.note || base.sensitivitySub,
    cleanPassRate: passRate,
    falseAlarmSub: far !== null ? `${far} false alarms / hr` : base.falseAlarmSub,
    delaySec: delay,
    delayDiff: state.currentModel === 'cnn' ? 'Model eval' : 'Baseline',
    uncertainRate: uncRate
  };
}

function renderMetrics() {
  const m = getActiveMetrics();
  document.getElementById('peak-model-badge').textContent = m.label;
  document.getElementById('peak-blue-tag').textContent = m.tag;
  document.getElementById('metric-sensitivity').textContent = m.sensitivity.toFixed(1) + '%';
  document.getElementById('metric-sensitivity-sub').textContent = m.sensitivitySub;
  document.getElementById('metric-pass').textContent = m.cleanPassRate.toFixed(1) + '%';
  document.getElementById('metric-far-sub').textContent = m.falseAlarmSub;
  document.getElementById('metric-delay').textContent = m.delaySec.toFixed(1) + ' s';
  document.getElementById('metric-delay-pill').textContent = m.delayDiff;
  document.getElementById('metric-uncertain').textContent = m.uncertainRate.toFixed(1) + '%';
}

function renderAll() {
  renderConnectionStatus();
  renderSegmentButtons();
  renderHeroAndHeader();
  renderMetrics();
  renderRiskPanel();
  renderAlertLog();
  drawEEG();
}

// ---------------------------------------------------------------------------
// 7B. Experimental 2-Hour Seizure Risk Forecast Logic & Rendering
// ---------------------------------------------------------------------------

function normalizeRiskStatusLabel(rawStatus, scorePct) {
  const upper = String(rawStatus || '').trim().toUpperCase();
  if (upper.includes('ELEVATED') || upper.includes('HIGH')) return 'Risk elevated';
  if (upper.includes('MODERATE') || upper.includes('MEDIUM') || upper.includes('UNCERTAIN')) return 'Moderate risk';
  if (upper.includes('LOW')) return 'Low risk';
  if (typeof scorePct === 'number' && !Number.isNaN(scorePct)) {
    if (scorePct >= 65) return 'Risk elevated';
    if (scorePct >= 35) return 'Moderate risk';
    return 'Low risk';
  }
  return 'Unavailable';
}

function formatLocalTimestamp(isoOrMs) {
  if (!isoOrMs) return '--:--:--';
  const d = new Date(isoOrMs);
  if (Number.isNaN(d.getTime())) return String(isoOrMs);
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function formatFreshnessAge(ageSec) {
  if (typeof ageSec !== 'number' || Number.isNaN(ageSec) || ageSec < 0) return 'Unknown';
  const rounded = Math.round(ageSec);
  if (rounded < 60) return `${rounded}s ago`;
  const mins = Math.floor(rounded / 60);
  const remSec = rounded % 60;
  if (mins < 60) return remSec > 0 ? `${mins}m ${remSec}s ago` : `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  return `${hrs}h ${mins % 60}m ago`;
}

function applyDemoRiskForecast() {
  const preset = DEMO_RISK_FORECASTS[state.currentDemoKey] || DEMO_RISK_FORECASTS.seizure;
  const nowMs = Date.now();
  const isStale = preset.dataAgeSec > RISK_FORECAST_CONFIG.staleThresholdSec;

  state.risk = {
    statusState: isStale ? 'stale' : 'offline',
    isDemo: true,
    riskScore: preset.riskScore,
    riskStatus: preset.status,
    seizureDetected: false,
    predictionTimestamp: nowMs,
    eegTimestamp: nowMs - preset.dataAgeSec * 1000,
    dataAgeSec: preset.dataAgeSec,
    isStale,
    horizonHours: RISK_FORECAST_CONFIG.defaultHorizonHours,
    modelLabel: `Demo (${DEMO_MODELS[state.currentModel].label})`,
    summary: preset.summary,
    errorMessage: null
  };
}

function normalizeRiskForecastResponse(raw) {
  const R = RISK_FIELD_PLACEHOLDERS;
  const rawScore = Number(raw[R.riskScore] ?? raw.score ?? raw.probability);
  if (Number.isNaN(rawScore)) {
    throw new Error('Backend risk response is missing a valid numeric risk_score.');
  }
  const scorePct = Math.max(0, Math.min(100, rawScore <= 1 ? rawScore * 100 : rawScore));

  const predTs = raw[R.predictionTimestamp] || Date.now();
  const eegTs = raw[R.eegTimestamp] || null;

  let dataAgeSec = typeof raw[R.dataAgeSec] === 'number' ? raw[R.dataAgeSec] : null;
  if (dataAgeSec === null && eegTs) {
    const parsedEeg = new Date(eegTs).getTime();
    if (!Number.isNaN(parsedEeg)) {
      dataAgeSec = Math.max(0, (Date.now() - parsedEeg) / 1000);
    }
  }

  const isStale = Boolean(raw[R.isStale]) ||
    (typeof dataAgeSec === 'number' && dataAgeSec > RISK_FORECAST_CONFIG.staleThresholdSec);

  const rawHours = Number(raw[R.horizonHours]);
  const rawMinutes = Number(raw.horizon_minutes);
  const horizonHours = !Number.isNaN(rawHours) && rawHours > 0
    ? rawHours
    : (!Number.isNaN(rawMinutes) && rawMinutes > 0 ? Math.round((rawMinutes / 60) * 10) / 10 : RISK_FORECAST_CONFIG.defaultHorizonHours);

  return {
    riskScore: Math.round(scorePct),
    riskStatus: normalizeRiskStatusLabel(raw[R.status], scorePct),
    seizureDetected: raw[R.seizureDetected] === true,
    predictionTimestamp: predTs,
    eegTimestamp: eegTs,
    dataAgeSec,
    isStale,
    horizonHours,
    modelLabel: raw[R.modelName] || DEMO_MODELS[state.currentModel].label,
    summary: raw[R.summary] || `Experimental ${horizonHours}-hour seizure risk forecast computed by backend service.`
  };
}

function applyBackendRiskForecast(raw) {
  const normalized = normalizeRiskForecastResponse(raw);
  state.risk = {
    statusState: normalized.isStale ? 'stale' : 'ready',
    isDemo: false,
    riskScore: normalized.riskScore,
    riskStatus: normalized.riskStatus,
    seizureDetected: normalized.seizureDetected,
    predictionTimestamp: normalized.predictionTimestamp,
    eegTimestamp: normalized.eegTimestamp,
    dataAgeSec: normalized.dataAgeSec,
    isStale: normalized.isStale,
    horizonHours: normalized.horizonHours,
    modelLabel: normalized.modelLabel,
    summary: normalized.summary,
    errorMessage: null
  };
}

async function refreshRiskForecast(manual = false) {
  state.risk.statusState = 'loading';
  state.risk.errorMessage = null;
  renderRiskPanel();

  if (!state.backendConnected) {
    if (manual) {
      const connected = await checkBackendHealth(false);
      if (connected) return; // checkBackendHealth triggers refreshRiskForecast(false)
    }
    applyDemoRiskForecast();
    renderRiskPanel();
    return;
  }

  try {
    const patientInput = document.getElementById('patient-id-input');
    const patientId = patientInput ? patientInput.value.trim() : '';
    const params = new URLSearchParams();
    if (patientId) params.set('patient_id', patientId);
    params.set('model', state.currentModel);
    params.set('horizon_hours', String(RISK_FORECAST_CONFIG.defaultHorizonHours));

    const raw = await apiFetchJson(`${API_ENDPOINTS.riskForecast}?${params.toString()}`, { method: 'GET' }, 8000);
    applyBackendRiskForecast(raw);
  } catch (err) {
    state.risk = {
      ...state.risk,
      statusState: 'error',
      isDemo: false,
      riskScore: null,
      riskStatus: 'Unavailable',
      seizureDetected: false,
      errorMessage: err.message || 'Failed to fetch 2-hour seizure risk forecast.'
    };
  }
  renderRiskPanel();
}

function tickRiskFreshness() {
  const r = state.risk;
  if (r.statusState === 'loading' || r.statusState === 'error') return;
  if (r.eegTimestamp) {
    const parsed = new Date(r.eegTimestamp).getTime();
    if (!Number.isNaN(parsed)) {
      r.dataAgeSec = Math.max(0, (Date.now() - parsed) / 1000);
      if (r.dataAgeSec > RISK_FORECAST_CONFIG.staleThresholdSec) {
        r.isStale = true;
        r.statusState = 'stale';
      }
      renderRiskPanel();
    }
  }
}

function renderRiskPanel() {
  const r = state.risk;
  const activeSeg = getActiveSegmentData();

  const sourceBadge = document.getElementById('risk-source-badge');
  const distinctionPill = document.getElementById('risk-distinction-pill');
  const freshnessPill = document.getElementById('risk-freshness-pill');
  const freshnessText = document.getElementById('risk-freshness-text');
  const refreshIcon = document.getElementById('risk-refresh-icon');
  const banner = document.getElementById('risk-state-banner');
  const bannerIcon = document.getElementById('risk-state-icon');
  const bannerMsg = document.getElementById('risk-state-message');
  const retryBtn = document.getElementById('risk-retry-btn');

  const scoreEl = document.getElementById('risk-score-value');
  const barEl = document.getElementById('risk-score-bar');
  const statusPill = document.getElementById('risk-status-pill');
  const comparisonNote = document.getElementById('risk-comparison-note');
  const predTimeEl = document.getElementById('risk-prediction-time');
  const modelNoteEl = document.getElementById('risk-model-note');
  const eegAgeEl = document.getElementById('risk-eeg-age');
  const eegTsEl = document.getElementById('risk-eeg-timestamp');
  const summaryEl = document.getElementById('risk-summary-text');
  const horizonTag = document.getElementById('risk-horizon-tag');
  const horizonSub = document.getElementById('risk-horizon-sub');

  if (!sourceBadge || !scoreEl) return;

  // Loading spinner on refresh button
  refreshIcon.classList.toggle('spin-icon', r.statusState === 'loading');

  // Source badge (Demo vs Live vs Error)
  if (r.statusState === 'error') {
    sourceBadge.className = 'inline-flex items-center gap-1 px-2.5 py-0.5 rounded-pill bg-alert-tint text-on-alert-tint font-label text-label-sm';
    sourceBadge.innerHTML = '<span class="material-symbols-outlined text-[13px]">error</span><span>API ERROR</span>';
  } else if (r.isDemo) {
    sourceBadge.className = 'inline-flex items-center gap-1 px-2.5 py-0.5 rounded-pill bg-warn-tint text-on-warn-tint font-label text-label-sm';
    sourceBadge.innerHTML = '<span class="material-symbols-outlined text-[13px]">science</span><span>DEMO DATA</span>';
  } else {
    sourceBadge.className = 'inline-flex items-center gap-1 px-2.5 py-0.5 rounded-pill bg-forest-tint text-on-forest-tint font-label text-label-sm';
    sourceBadge.innerHTML = '<span class="material-symbols-outlined text-[13px]">cloud_done</span><span>LIVE BACKEND</span>';
  }

  // Distinguish "Risk elevated" (forecast) from "Seizure detected" (explicit backend detection only)
  const backendSeizureDetected = !r.isDemo && (r.seizureDetected === true || (!activeSeg.isDemo && activeSeg.status === 'SEIZURE ALERT'));
  if (backendSeizureDetected) {
    distinctionPill.textContent = 'Seizure detected';
    distinctionPill.className = 'inline-flex items-center gap-1 px-2.5 py-0.5 rounded-pill bg-alert-tint text-on-alert-tint border border-alert-crimson/30 font-mono text-[11px]';
  } else if (r.isDemo) {
    distinctionPill.textContent = 'Demo preset · Risk elevated ≠ Seizure detected';
    distinctionPill.className = 'inline-flex items-center gap-1 px-2.5 py-0.5 rounded-pill bg-glass-well border border-glass-border font-mono text-[11px] text-ink-muted';
  } else {
    distinctionPill.textContent = 'Risk elevated ≠ Seizure detected';
    distinctionPill.className = 'inline-flex items-center gap-1 px-2.5 py-0.5 rounded-pill bg-glass-well border border-glass-border font-mono text-[11px] text-ink-muted';
  }

  // State notice banner (Loading / Offline / Stale Data / API Error)
  retryBtn.classList.add('hidden');
  bannerIcon.classList.remove('spin-icon', 'text-forest', 'text-warn-amber', 'text-alert-crimson');

  if (r.statusState === 'loading') {
    banner.className = 'rounded-card px-3.5 py-2.5 border bg-forest-tint/60 border-forest/30 flex items-center justify-between gap-3';
    bannerIcon.textContent = 'progress_activity';
    bannerIcon.classList.add('text-forest', 'spin-icon');
    bannerMsg.textContent = state.backendConnected
      ? `Fetching 2-hour risk forecast from ${state.apiBaseUrl}${API_ENDPOINTS.riskForecast}...`
      : 'Refreshing mock demo forecast...';
  } else if (r.statusState === 'error') {
    banner.className = 'rounded-card px-3.5 py-2.5 border bg-alert-tint/80 border-alert-crimson/30 flex items-center justify-between gap-3';
    bannerIcon.textContent = 'cloud_off';
    bannerIcon.classList.add('text-alert-crimson');
    bannerMsg.textContent = `Offline / API error (${r.errorMessage}). Live forecast unavailable — no synthetic values shown.`;
    retryBtn.classList.remove('hidden');
  } else if (r.statusState === 'stale') {
    banner.className = 'rounded-card px-3.5 py-2.5 border bg-warn-tint/80 border-warn-amber/30 flex items-center justify-between gap-3';
    bannerIcon.textContent = 'update_disabled';
    bannerIcon.classList.add('text-warn-amber');
    bannerMsg.textContent = r.isDemo
      ? 'Demo Stale-Data State: Mock EEG data is older than 5 minutes — 2-hour forecast may be outdated.'
      : 'Stale EEG Data: Latest EEG sample is older than 5 minutes. Upload or stream fresh EEG to refresh forecast.';
  } else if (r.statusState === 'offline' || r.isDemo) {
    banner.className = 'rounded-card px-3.5 py-2.5 border bg-warn-tint/60 border-warn-amber/25 flex items-center justify-between gap-3';
    bannerIcon.textContent = 'science';
    bannerIcon.classList.add('text-warn-amber');
    bannerMsg.textContent = 'Backend offline — displaying clearly labeled demo mock data for the 2-hour forecast.';
  } else {
    banner.classList.add('hidden');
  }

  // Freshness pill
  const ageText = formatFreshnessAge(r.dataAgeSec);
  if (r.statusState === 'error') {
    freshnessPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-pill bg-alert-tint text-on-alert-tint font-mono text-[11px]';
    freshnessText.textContent = 'Unavailable';
  } else if (r.isStale) {
    freshnessPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-pill bg-warn-tint text-on-warn-tint font-mono text-[11px]';
    freshnessText.textContent = `Stale · ${ageText}`;
  } else {
    freshnessPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-pill bg-forest-tint text-on-forest-tint font-mono text-[11px]';
    freshnessText.textContent = `Fresh · ${ageText}`;
  }

  // Horizon & summary
  const horizonHours = r.horizonHours || RISK_FORECAST_CONFIG.defaultHorizonHours;
  const horizonLabel = `${horizonHours} ${horizonHours === 1 ? 'hour' : 'hours'}`;
  horizonTag.textContent = horizonLabel;
  if (horizonSub) horizonSub.textContent = `Next ${horizonLabel}`;
  summaryEl.textContent = r.summary;

  if (r.statusState === 'error' || r.riskScore === null) {
    scoreEl.textContent = '—';
    barEl.style.width = '0%';
    barEl.className = 'h-full rounded-pill bg-ink-muted/30 transition-all duration-500';
    statusPill.textContent = 'Unavailable';
    statusPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-pill bg-alert-tint text-on-alert-tint font-label text-label-sm';
    comparisonNote.textContent = 'Unable to retrieve 2-hour forecast from backend.';
    predTimeEl.textContent = '--:--:--';
    modelNoteEl.textContent = 'Source: Backend API error';
    eegAgeEl.textContent = '—';
    eegTsEl.textContent = 'Last EEG sample: unavailable';
    return;
  }

  scoreEl.textContent = `${r.riskScore}%`;
  barEl.style.width = `${r.riskScore}%`;

  if (r.riskStatus === 'Risk elevated') {
    barEl.className = 'h-full rounded-pill bg-warn-amber transition-all duration-500';
    statusPill.textContent = 'Risk elevated';
    statusPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-pill bg-warn-tint text-on-warn-tint font-label text-label-sm';
    comparisonNote.textContent = backendSeizureDetected
      ? 'Seizure detected explicitly reported by backend; 2-hour forecast shows Risk elevated.'
      : 'Forecast that a seizure may occur within the next 2 hours; not a confirmed seizure.';
  } else if (r.riskStatus === 'Moderate risk') {
    barEl.className = 'h-full rounded-pill bg-warn-amber/80 transition-all duration-500';
    statusPill.textContent = 'Moderate risk';
    statusPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-pill bg-warn-tint text-on-warn-tint font-label text-label-sm';
    comparisonNote.textContent = 'Moderate 2-hour forecast — not a confirmed seizure or medical diagnosis.';
  } else {
    barEl.className = 'h-full rounded-pill bg-forest transition-all duration-500';
    statusPill.textContent = 'Low risk';
    statusPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-pill bg-forest-tint text-on-forest-tint font-label text-label-sm';
    comparisonNote.textContent = 'Low 2-hour forecast — not a clinical guarantee.';
  }

  predTimeEl.textContent = formatLocalTimestamp(r.predictionTimestamp);
  modelNoteEl.textContent = `Source: ${r.modelLabel}`;
  eegAgeEl.textContent = r.isStale ? `Stale (${ageText})` : ageText;
  eegTsEl.textContent = `Last EEG sample: ${formatLocalTimestamp(r.eegTimestamp)}`;
}

// ---------------------------------------------------------------------------
// 8. Peak Chart Animations
// ---------------------------------------------------------------------------

function animateValue(el, start, end, duration, suffix) {
  const startTime = performance.now();
  function frame(now) {
    const progress = Math.min((now - startTime) / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    el.textContent = (start + (end - start) * eased).toFixed(1) + suffix;
    if (progress < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

function replayPeakAnimations() {
  ['path-blue', 'path-emerald', 'dot-blue-halo', 'dot-blue', 'dot-emerald-halo', 'dot-emerald'].forEach((id) => {
    const el = document.getElementById(id);
    if (!el) return;
    const clone = el.cloneNode(true);
    el.parentNode.replaceChild(clone, el);
  });
  const m = getActiveMetrics();
  animateValue(document.getElementById('metric-sensitivity'), 0, m.sensitivity, 1100, '%');
  animateValue(document.getElementById('metric-pass'), 0, m.cleanPassRate, 1100, '%');
}

// ---------------------------------------------------------------------------
// 9. HiDPI Multi-Channel EEG Canvas Renderer & Playback
// ---------------------------------------------------------------------------

function updatePlayheadReadout(durationSec) {
  const total = durationSec || getActiveSegmentData().durationSec;
  const curStr = state.playhead.toFixed(1).padStart(4, '0');
  const totStr = total.toFixed(1).padStart(4, '0');
  document.getElementById('playhead-time').textContent = `${curStr}s / ${totStr}s`;
}

function togglePlay() {
  state.isPlaying = !state.isPlaying;
  state.lastFrameTime = null;
  const icon = state.isPlaying ? 'pause' : 'play_arrow';
  document.getElementById('play-icon').textContent = icon;
  const mobileIcon = document.getElementById('mobile-play-icon');
  if (mobileIcon) mobileIcon.textContent = icon;
}

function restartPlayback() {
  state.playhead = 0;
  const seg = getActiveSegmentData();
  document.getElementById('eeg-scrubber').value = '0';
  updatePlayheadReadout(seg.durationSec);
  drawEEG();
}

function cyclePlaybackSpeed() {
  state.playbackSpeedIndex = (state.playbackSpeedIndex + 1) % PLAYBACK_SPEEDS.length;
  const speed = PLAYBACK_SPEEDS[state.playbackSpeedIndex];
  document.getElementById('btn-speed').textContent = speed + '×';
}

function scrubTo(val) {
  const seg = getActiveSegmentData();
  state.playhead = Math.max(0, Math.min(seg.durationSec, parseFloat(val) || 0));
  updatePlayheadReadout(seg.durationSec);
  drawEEG();
}

function getDemoSampleValue(channelIdx, timeSec, segmentKey) {
  let yVal = Math.sin(timeSec * 10 + channelIdx * 1.4) * 3.5 + Math.cos(timeSec * 23 + channelIdx) * 1.5;
  if (segmentKey === 'seizure' && timeSec >= 2.8 && timeSec <= 7.6) {
    yVal += Math.sin(timeSec * 18.8 + channelIdx * 0.5) * 10 + Math.sin(timeSec * 56) * 4.5;
  } else if (segmentKey === 'uncertain' && timeSec >= 1.8 && timeSec <= 7.4) {
    yVal += (Math.sin(timeSec * 97 + channelIdx * 3) + Math.cos(timeSec * 143 + channelIdx)) * 8;
  }
  return yVal;
}

function drawEEG() {
  const canvas = document.getElementById('eeg-canvas');
  if (!canvas) return;

  const rect = canvas.getBoundingClientRect();
  const cssWidth = Math.max(260, rect.width || 540);
  const cssHeight = Math.max(150, rect.height || 170);
  const dpr = window.devicePixelRatio || 1;

  if (canvas.width !== Math.round(cssWidth * dpr) || canvas.height !== Math.round(cssHeight * dpr)) {
    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
  }

  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssWidth, cssHeight);

  const seg = getActiveSegmentData();
  const duration = seg.durationSec;
  const leftPad = 52;
  const bottomPad = 16;
  const plotWidth = Math.max(120, cssWidth - leftPad - 6);
  const plotHeight = cssHeight - bottomPad;

  // Vertical time grid + axis labels
  ctx.strokeStyle = 'rgba(31, 27, 24, 0.08)';
  ctx.fillStyle = '#575049';
  ctx.font = '500 10px "Red Hat Mono", monospace';
  ctx.lineWidth = 1;

  const tickCount = 5;
  for (let i = 0; i <= tickCount; i++) {
    const frac = i / tickCount;
    const x = leftPad + frac * plotWidth;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, plotHeight);
    ctx.stroke();

    const secLabel = (frac * duration).toFixed(1) + 's';
    const textX = i === tickCount ? x - 26 : (i === 0 ? x + 2 : x - 12);
    ctx.fillText(secLabel, textX, cssHeight - 3);
  }

  // Highlight region for seizure / uncertain window
  if (seg.bandColor && seg.highlightRange) {
    const [hStart, hEnd] = seg.highlightRange;
    const x1 = leftPad + (Math.max(0, hStart) / duration) * plotWidth;
    const x2 = leftPad + (Math.min(duration, hEnd) / duration) * plotWidth;
    if (x2 > x1) {
      ctx.fillStyle = seg.bandColor;
      ctx.fillRect(x1, 0, x2 - x1, plotHeight);
    }
  } else if (seg.bandColor && !seg.isDemo) {
    // Subtle full-window tint if backend flagged the whole segment
    ctx.fillStyle = seg.bandColor;
    ctx.fillRect(leftPad, 0, plotWidth, plotHeight);
  }

  // Channel rows
  const numChannels = Math.max(1, seg.signals ? seg.signals.length : seg.channels.length);
  const rowH = plotHeight / numChannels;

  for (let c = 0; c < numChannels; c++) {
    const cy = rowH * c + rowH / 2;

    // Subtle channel baseline
    ctx.strokeStyle = 'rgba(31, 27, 24, 0.06)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(leftPad, cy);
    ctx.lineTo(leftPad + plotWidth, cy);
    ctx.stroke();

    // Channel label in left margin
    const chLabel = seg.channels[c] || `Ch ${c + 1}`;
    ctx.fillStyle = '#575049';
    ctx.font = '500 10px "Red Hat Mono", monospace';
    ctx.fillText(chLabel.slice(0, 7), 4, cy + 3);

    // Waveform path
    ctx.beginPath();
    ctx.strokeStyle = seg.waveColor;
    ctx.lineWidth = 1.4;

    if (!seg.isDemo && seg.signals && seg.signals[c] && seg.signals[c].length > 1) {
      const arr = seg.signals[c];
      // Compute robust channel scale (mean + max abs deviation)
      let sum = 0;
      for (let i = 0; i < arr.length; i++) sum += Number(arr[i]) || 0;
      const mean = sum / arr.length;

      let maxAbs = 1e-6;
      for (let i = 0; i < arr.length; i++) {
        const diff = Math.abs((Number(arr[i]) || 0) - mean);
        if (diff > maxAbs) maxAbs = diff;
      }

      const ampScale = (rowH * 0.38) / maxAbs;
      const steps = Math.min(Math.floor(plotWidth), arr.length);

      for (let s = 0; s < steps; s++) {
        const idx = Math.min(arr.length - 1, Math.floor((s / (steps - 1)) * (arr.length - 1)));
        const x = leftPad + (s / (steps - 1)) * plotWidth;
        const py = cy - ((Number(arr[idx]) || 0) - mean) * ampScale;
        if (s === 0) ctx.moveTo(x, py);
        else ctx.lineTo(x, py);
      }
    } else {
      const steps = Math.floor(plotWidth);
      for (let s = 0; s <= steps; s++) {
        const t = (s / steps) * duration;
        const x = leftPad + s;
        const py = cy + getDemoSampleValue(c, t, state.currentDemoKey) * (rowH / 38);
        if (s === 0) ctx.moveTo(x, py);
        else ctx.lineTo(x, py);
      }
    }
    ctx.stroke();
  }

  // Playhead vertical cursor
  const px = leftPad + (state.playhead / duration) * plotWidth;
  ctx.strokeStyle = '#1F1B18';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(px, 0);
  ctx.lineTo(px, plotHeight);
  ctx.stroke();

  // Playhead cap dot
  ctx.fillStyle = '#1F1B18';
  ctx.beginPath();
  ctx.arc(px, 4, 3, 0, Math.PI * 2);
  ctx.fill();
}

function playbackLoop(timestamp) {
  if (state.isPlaying) {
    if (state.lastFrameTime !== null) {
      const dt = (timestamp - state.lastFrameTime) / 1000;
      const speed = PLAYBACK_SPEEDS[state.playbackSpeedIndex];
      const seg = getActiveSegmentData();
      state.playhead = (state.playhead + dt * speed) % seg.durationSec;

      const sc = document.getElementById('eeg-scrubber');
      if (sc) sc.value = state.playhead.toFixed(2);
      updatePlayheadReadout(seg.durationSec);
      drawEEG();
    }
    state.lastFrameTime = timestamp;
  } else {
    state.lastFrameTime = null;
  }
  requestAnimationFrame(playbackLoop);
}

// ---------------------------------------------------------------------------
// 10. Caregiver Alert Log & Human-in-the-Loop Review
// ---------------------------------------------------------------------------

function toggleLogView(forceOpen) {
  const drawer = document.getElementById('alert-log-drawer');
  const shouldOpen = typeof forceOpen === 'boolean' ? forceOpen : drawer.classList.contains('hidden');
  drawer.classList.toggle('hidden', !shouldOpen);
  if (shouldOpen) {
    drawer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

function setLogFilter(filter) {
  state.logFilter = filter;
  document.querySelectorAll('.log-filter-btn').forEach((btn) => {
    const active = btn.dataset.logFilter === filter;
    btn.className = active
      ? 'log-filter-btn px-3 py-1 rounded-pill font-label text-label-sm bg-espresso text-on-espresso'
      : 'log-filter-btn px-3 py-1 rounded-pill font-label text-label-sm text-ink-muted hover:text-ink';
  });
  renderAlertLog();
}

function addAlertEntry(entry) {
  const now = new Date().toTimeString().slice(0, 8);
  state.alerts.unshift({
    id: 'alert_' + Date.now() + '_' + Math.random().toString(16).slice(2, 6),
    backendId: entry.backendId ?? null,
    time: entry.time || now,
    segmentName: entry.segmentName,
    source: entry.source,
    model: entry.model,
    status: entry.status,
    confidenceText: entry.confidenceText,
    action: entry.action,
    reviewState: entry.reviewState || 'Pending Review',
    reviewNote: entry.reviewNote || ''
  });
  renderAlertLog();
}

async function triggerCaregiverAction() {
  const seg = getActiveSegmentData();
  const modelLabel = DEMO_MODELS[state.currentModel].label;
  let backendId = null;

  if (state.backendConnected) {
    try {
      const payload = {
        recording_id: seg.recordingId,
        segment_id: seg.id,
        segment_name: seg.name,
        status: seg.status,
        confidence: seg.confidenceRaw,
        model: state.currentModel,
        action_type: seg.status === 'UNCERTAIN' ? 'HUMAN_REVIEW' : 'CAREGIVER_ALERT',
        message: seg.actionLabel
      };
      const res = await apiFetchJson(API_ENDPOINTS.alerts, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      }, 6000);
      backendId = res?.id ?? res?.alert_id ?? null;
    } catch (err) {
      showStatusBanner('warn', 'Alert Saved Locally Only', `Failed to dispatch alert to FastAPI ${API_ENDPOINTS.alerts} (${err.message}).`);
    }
  }

  addAlertEntry({
    backendId,
    segmentName: seg.name,
    source: seg.sourceTag,
    model: modelLabel,
    status: seg.status,
    confidenceText: seg.confidenceText,
    action: backendId ? `${seg.actionLabel} (API synced)` : seg.actionLabel,
    reviewState: 'Pending Review'
  });

  showToast(seg.actionLabel, `${seg.name} logged (${seg.status}).`, 'notifications_active');
}

async function requestHumanReview() {
  const seg = getActiveSegmentData();
  const modelLabel = DEMO_MODELS[state.currentModel].label;
  let backendId = null;

  if (state.backendConnected) {
    try {
      const res = await apiFetchJson(API_ENDPOINTS.alerts, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          recording_id: seg.recordingId,
          segment_id: seg.id,
          segment_name: seg.name,
          status: seg.status,
          confidence: seg.confidenceRaw,
          model: state.currentModel,
          action_type: 'HUMAN_REVIEW',
          message: 'Queued for clinician/caregiver verification'
        })
      }, 6000);
      backendId = res?.id ?? res?.alert_id ?? null;
    } catch (_) {
      // Keep local log entry even if optional endpoint is absent
    }
  }

  addAlertEntry({
    backendId,
    segmentName: seg.name,
    source: seg.sourceTag,
    model: modelLabel,
    status: seg.status,
    confidenceText: seg.confidenceText,
    action: 'Queued for clinician review',
    reviewState: 'Needs Review'
  });

  toggleLogView(true);
  showToast('Review Requested', `${seg.name} queued in Caregiver Alert Log.`, 'rate_review');
}

async function submitAlertReview(alertId, decisionLabel, noteText) {
  const target = state.alerts.find((a) => a.id === alertId);
  if (!target) return;

  target.reviewState = decisionLabel;
  if (typeof noteText === 'string' && noteText.trim()) {
    target.reviewNote = noteText.trim();
  }

  if (state.backendConnected && target.backendId) {
    try {
      await apiFetchJson(API_ENDPOINTS.reviewAlert(target.backendId), {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          review_status: decisionLabel,
          review_note: target.reviewNote
        })
      }, 6000);
    } catch (err) {
      showStatusBanner('warn', 'Review Updated Locally', `Could not sync review to FastAPI (${err.message}).`);
    }
  }

  renderAlertLog();
  showToast('Review Updated', `${target.segmentName} marked as "${decisionLabel}".`, 'check_circle');
}

function openReviewNoteBar(alertId) {
  const target = state.alerts.find((a) => a.id === alertId);
  if (!target) return;
  state.activeReviewAlertId = alertId;
  document.getElementById('review-note-target').textContent = `Note for ${target.segmentName}:`;
  document.getElementById('review-note-input').value = target.reviewNote || '';
  document.getElementById('review-note-bar').classList.remove('hidden');
  document.getElementById('review-note-input').focus();
}

function cancelReviewNote() {
  state.activeReviewAlertId = null;
  document.getElementById('review-note-bar').classList.add('hidden');
}

function submitPendingReviewNote() {
  if (!state.activeReviewAlertId) return;
  const note = document.getElementById('review-note-input').value;
  const target = state.alerts.find((a) => a.id === state.activeReviewAlertId);
  const nextState = target && (target.reviewState === 'Pending Review' || target.reviewState === 'Needs Review')
    ? 'Reviewed'
    : (target ? target.reviewState : 'Reviewed');
  submitAlertReview(state.activeReviewAlertId, nextState, note);
  cancelReviewNote();
}

function renderAlertLog() {
  const tbody = document.getElementById('alert-log-body');
  const pendingCount = state.alerts.filter((a) => a.reviewState === 'Pending Review' || a.reviewState === 'Needs Review').length;

  const badge = document.getElementById('alert-badge-count');
  badge.textContent = String(pendingCount);
  badge.classList.toggle('hidden', pendingCount === 0);

  document.getElementById('inline-log-count').textContent = String(state.alerts.length);

  const filtered = state.alerts.filter((item) => {
    if (state.logFilter === 'seizure') return item.status === 'SEIZURE ALERT';
    if (state.logFilter === 'pending') return item.reviewState === 'Pending Review' || item.reviewState === 'Needs Review';
    return true;
  });

  if (filtered.length === 0) {
    tbody.innerHTML = '<tr><td colspan="6" class="py-4 text-center font-body text-body-sm text-ink-muted">No alert entries match this filter.</td></tr>';
    return;
  }

  tbody.innerHTML = filtered.map((item) => {
    const visuals = getStatusVisuals(item.status);
    const reviewBadgeClass = item.reviewState === 'Confirmed Seizure'
      ? 'bg-alert-tint text-on-alert-tint'
      : (item.reviewState === 'False Alarm'
        ? 'bg-forest-tint text-on-forest-tint'
        : 'bg-warn-tint text-on-warn-tint');

    const noteLine = item.reviewNote
      ? `<p class="font-body text-[11px] text-ink-muted mt-0.5">Note: ${escapeHtml(item.reviewNote)}</p>`
      : '';

    return `
      <tr>
        <td class="py-2.5 pr-4 font-mono text-mono-sm text-ink tabular-nums align-top">${escapeHtml(item.time)}</td>
        <td class="py-2.5 pr-4 align-top">
          <p class="font-body text-body-sm text-ink font-medium">${escapeHtml(item.segmentName)}</p>
          <p class="font-mono text-[11px] text-ink-muted">${escapeHtml(item.source)} · ${escapeHtml(item.confidenceText)}</p>
        </td>
        <td class="py-2.5 pr-4 font-body text-body-sm text-ink-muted align-top">${escapeHtml(item.model)}</td>
        <td class="py-2.5 pr-4 align-top">
          <span class="inline-block px-2 py-0.5 rounded-pill ${visuals.pillClass} font-label text-label-sm whitespace-nowrap">${escapeHtml(item.status)}</span>
        </td>
        <td class="py-2.5 pr-4 align-top">
          <p class="font-body text-body-sm text-ink">${escapeHtml(item.action)}</p>
          <span class="inline-block mt-1 px-2 py-0.5 rounded-pill ${reviewBadgeClass} font-label text-[10px]">${escapeHtml(item.reviewState)}</span>
          ${noteLine}
        </td>
        <td class="py-2.5 text-right align-top whitespace-nowrap">
          <div class="inline-flex items-center gap-1">
            <button type="button" onclick="submitAlertReview('${escapeHtml(item.id)}', 'Confirmed Seizure')" class="px-2.5 py-1 rounded-pill bg-glass-well border border-glass-border font-label text-[11px] text-ink hover:bg-alert-tint hover:text-on-alert-tint transition-colors">Confirm</button>
            <button type="button" onclick="submitAlertReview('${escapeHtml(item.id)}', 'False Alarm')" class="px-2.5 py-1 rounded-pill bg-glass-well border border-glass-border font-label text-[11px] text-ink hover:bg-forest-tint hover:text-on-forest-tint transition-colors">False Alarm</button>
            <button type="button" onclick="openReviewNoteBar('${escapeHtml(item.id)}')" class="px-2.5 py-1 rounded-pill bg-glass-card border border-glass-border font-label text-[11px] text-ink-muted hover:text-ink transition-colors">Note</button>
          </div>
        </td>
      </tr>
    `;
  }).join('');
}

function exportAlertLogCsv() {
  const headers = ['Time', 'Segment', 'Source', 'Model', 'Status', 'Confidence', 'Action', 'ReviewState', 'ReviewNote'];
  const rows = state.alerts.map((a) => [
    a.time, a.segmentName, a.source, a.model, a.status, a.confidenceText, a.action, a.reviewState, a.reviewNote
  ].map((cell) => `"${String(cell || '').replace(/"/g, '""')}"`).join(','));

  const csv = [headers.join(','), ...rows].join('\n');
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'neuromitra_alert_log.csv';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
  showToast('Log Exported', 'Downloaded neuromitra_alert_log.csv', 'download');
}

// ---------------------------------------------------------------------------
// 11. Navigation, Banners, Modals & Toast Notifications
// ---------------------------------------------------------------------------

function setActiveDock(viewName) {
  const ids = {
    overview: 'dock-overview',
    upload: 'dock-upload',
    waveform: 'dock-waveform',
    log: 'dock-log'
  };
  Object.entries(ids).forEach(([key, elId]) => {
    const el = document.getElementById(elId);
    if (!el) return;
    if (key === viewName) {
      el.className = 'w-11 h-11 rounded-pill dock-btn-active flex items-center justify-center transition-colors';
    } else {
      el.className = 'w-11 h-11 rounded-pill text-ink-muted hover:text-ink hover:bg-glass-card flex items-center justify-center transition-colors';
    }
  });
}

function navigateTo(viewName) {
  setActiveDock(viewName);
  if (viewName === 'overview') {
    document.getElementById('command-center-top').scrollIntoView({ behavior: 'smooth', block: 'start' });
    replayPeakAnimations();
  } else if (viewName === 'upload') {
    document.getElementById('upload-section').scrollIntoView({ behavior: 'smooth', block: 'center' });
  } else if (viewName === 'waveform') {
    document.getElementById('waveform-section').scrollIntoView({ behavior: 'smooth', block: 'center' });
    togglePlay();
  } else if (viewName === 'log') {
    toggleLogView(true);
  }
}

function showStatusBanner(type, title, message) {
  const banner = document.getElementById('status-banner');
  const icon = document.getElementById('status-banner-icon');
  document.getElementById('status-banner-title').textContent = title;
  document.getElementById('status-banner-message').textContent = message;

  icon.classList.remove('spin-icon', 'text-alert-crimson', 'text-warn-amber', 'text-forest');
  banner.className = 'rounded-card px-4 py-3 border flex items-start justify-between gap-3';

  if (type === 'error') {
    banner.classList.add('bg-alert-tint/80', 'border-alert-crimson/30');
    icon.textContent = 'error';
    icon.classList.add('text-alert-crimson');
  } else if (type === 'loading') {
    banner.classList.add('bg-forest-tint/70', 'border-forest/30');
    icon.textContent = 'progress_activity';
    icon.classList.add('text-forest', 'spin-icon');
  } else {
    banner.classList.add('bg-warn-tint/80', 'border-warn-amber/30');
    icon.textContent = 'warning';
    icon.classList.add('text-warn-amber');
  }
}

function hideStatusBanner() {
  document.getElementById('status-banner').classList.add('hidden');
}

function showToast(title, body, icon) {
  document.getElementById('toast-title').textContent = title;
  document.getElementById('toast-body').textContent = body;
  document.getElementById('toast-icon').textContent = icon || 'notifications_active';
  document.getElementById('caregiver-toast').classList.remove('hidden');
  if (state.toastTimer) clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(hideToast, 3600);
}

function hideToast() {
  document.getElementById('caregiver-toast').classList.add('hidden');
}

function openApiModal() {
  document.getElementById('api-base-url-input').value = state.apiBaseUrl;
  document.getElementById('api-settings-modal').classList.remove('hidden');
  checkBackendHealth(false);
}

function closeApiModal() {
  document.getElementById('api-settings-modal').classList.add('hidden');
}

async function saveAndTestApiUrl() {
  const input = document.getElementById('api-base-url-input').value;
  saveApiUrl(input);
  document.getElementById('upload-endpoint-preview').textContent = `${state.apiBaseUrl}${API_ENDPOINTS.analyze}`;
  await checkBackendHealth(true);
}

// ---------------------------------------------------------------------------
// 12. Event Listeners & Initialization
// ---------------------------------------------------------------------------

function initDropzoneAndEvents() {
  const fileInput = document.getElementById('eeg-file-input');
  const dropzone = document.getElementById('eeg-dropzone');

  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      handleSelectedFile(e.target.files[0]);
    }
  });

  ['dragenter', 'dragover'].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      dropzone.classList.add('dropzone-active');
    });
  });

  ['dragleave', 'drop'].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      dropzone.classList.remove('dropzone-active');
    });
  });

  dropzone.addEventListener('drop', (e) => {
    if (e.dataTransfer?.files?.[0]) {
      handleSelectedFile(e.dataTransfer.files[0]);
    }
  });

  // Canvas click-to-scrub & hover timestamp inspection
  const canvas = document.getElementById('eeg-canvas');
  const tooltip = document.getElementById('eeg-hover-tooltip');

  function getTimeFromMouseEvent(e) {
    const rect = canvas.getBoundingClientRect();
    const leftPad = 52;
    const plotWidth = Math.max(120, rect.width - leftPad - 6);
    const relX = Math.max(0, Math.min(plotWidth, e.clientX - rect.left - leftPad));
    const seg = getActiveSegmentData();
    return (relX / plotWidth) * seg.durationSec;
  }

  canvas.addEventListener('mousemove', (e) => {
    const t = getTimeFromMouseEvent(e);
    tooltip.textContent = `t = ${t.toFixed(2)}s`;
    tooltip.classList.remove('hidden');
  });

  canvas.addEventListener('mouseleave', () => {
    tooltip.classList.add('hidden');
  });

  canvas.addEventListener('click', (e) => {
    const t = getTimeFromMouseEvent(e);
    scrubTo(t);
  });

  // Responsive canvas redraw on resize
  if (typeof ResizeObserver !== 'undefined') {
    const observer = new ResizeObserver(() => drawEEG());
    observer.observe(canvas);
  } else {
    window.addEventListener('resize', drawEEG);
  }

  // Escape closes modal
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closeApiModal();
      cancelReviewNote();
    }
  });
}

function initApp() {
  document.getElementById('upload-endpoint-preview').textContent = `${state.apiBaseUrl}${API_ENDPOINTS.analyze}`;
  applyDemoRiskForecast();
  initDropzoneAndEvents();
  renderAll();
  replayPeakAnimations();
  requestAnimationFrame(playbackLoop);
  checkBackendHealth(false);
  setInterval(tickRiskFreshness, 15000);
}

document.addEventListener('DOMContentLoaded', initApp);
