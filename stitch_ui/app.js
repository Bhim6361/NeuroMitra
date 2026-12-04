/* NeuroMitra Stitch White-and-Green Glassy Frontend Controller */

const state = {
  user: { username: "demo", full_name: "Caregiver Mode", role: "Switch / Sign In" },
  patients: [],
  activePatientId: null,
  analyses: [],
  alerts: [],
  capabilities: null,
  currentFile: null,
  lastAnalysis: null,
  uncertainItems: [],
  selectedUncertainIndex: 0,
  simTimer: null,
  simPct: 0,
};

const VIEW_TITLES = {
  overview: "Overview",
  monitor: "Live EEG Monitor & Upload",
  simulation: "2 Hours Before Detection — Live Simulation",
  performance: "Performance & Evaluation (LOPO)",
  insights: "Model Insights",
  uncertain: "Signal Quality & Uncertain Review",
  alerts: "Alerts & Caregiver Mobile View",
  patients: "Data, Pipeline & Patient History",
  settings: "Settings & About",
};

const RF_TOP15 = [
  ["line_length_max", "Time-Domain", 0.138],
  ["std_max", "Time-Domain", 0.114],
  ["peak_max", "Time-Domain", 0.098],
  ["theta_rel_max", "Theta (4-8 Hz)", 0.087],
  ["delta_rel_max", "Delta (0.5-4 Hz)", 0.079],
  ["alpha_rel_med", "Alpha (8-13 Hz)", 0.071],
  ["beta_rel_max", "Beta (13-30 Hz)", 0.064],
  ["theta_logpow_med", "Theta (4-8 Hz)", 0.058],
  ["line_length_med", "Time-Domain", 0.052],
  ["delta_logpow_med", "Delta (0.5-4 Hz)", 0.047],
  ["gamma_rel_max", "Gamma (30-45 Hz)", 0.043],
  ["std_med", "Time-Domain", 0.039],
  ["beta_logpow_med", "Beta (13-30 Hz)", 0.035],
  ["alpha_logpow_med", "Alpha (8-13 Hz)", 0.031],
  ["peak_med", "Time-Domain", 0.026],
];

async function api(path, options = {}) {
  const resp = await fetch(path, options);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
  return data;
}

function showAuthAlert(msg, isError = true) {
  const box = document.getElementById("auth-alert");
  box.textContent = msg;
  box.className = `px-3 py-2 rounded border font-body text-body-md ${
    isError ? "bg-seizure-container text-on-seizure-container border-seizure" : "bg-normal-container text-on-normal-container border-normal"
  }`;
  box.classList.remove("hidden");
}

function switchView(viewName) {
  document.querySelectorAll(".view-section").forEach((el) => el.classList.add("hidden"));
  const target = document.getElementById(`view-${viewName}`);
  if (target) target.classList.remove("hidden");

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  document.getElementById("topbar-title").textContent = VIEW_TITLES[viewName] || "NeuroMitra";
}

function renderRfFeatureBars() {
  const wrap = document.getElementById("rf-features-bars");
  if (!wrap) return;
  wrap.innerHTML = RF_TOP15.map(([feat, band, w]) => {
    const pct = Math.round((w / 0.14) * 100);
    return `
      <div class="flex items-center gap-3">
        <span class="w-40 truncate text-light-on-surface">${feat}</span>
        <div class="flex-1 h-3 rounded-full bg-light-background border border-light-border overflow-hidden">
          <div class="h-full bg-primary" style="width:${pct}%"></div>
        </div>
        <span class="w-28 text-right text-light-on-surface-muted">${band}</span>
        <span class="w-12 text-right font-bold">${w.toFixed(3)}</span>
      </div>`;
  }).join("");
}

function renderHeroAndKpis() {
  const activePatient = state.patients.find((p) => p.id === state.activePatientId) || state.patients[0];
  document.getElementById("kpi-patient-code").textContent = activePatient ? activePatient.patient_code : "CHB01";
  document.getElementById("kpi-patient-name").textContent = activePatient ? activePatient.full_name : "Demo Patient";
  document.getElementById("mobile-patient-label").textContent = `${activePatient ? activePatient.patient_code : "CHB01"} · Caregiver`;

  const pAnalyses = state.analyses.filter((a) => !activePatient || a.patient_id === activePatient.id);
  const pAlerts = state.alerts.filter((a) => !activePatient || a.patient_id === activePatient.id);
  const activeAlerts = pAlerts.filter((a) => a.status === "Active");

  document.getElementById("kpi-analyses-count").textContent = String(pAnalyses.length);
  document.getElementById("kpi-alerts-count").textContent = String(activeAlerts.length);
  document.getElementById("nav-alert-count").textContent = String(activeAlerts.length);
  document.getElementById("topbar-alert-badge").textContent = String(activeAlerts.length);

  const latest = state.lastAnalysis || pAnalyses[0];
  const pill = document.getElementById("hero-status-pill");
  const statusText = document.getElementById("hero-status-text");
  const headline = document.getElementById("hero-headline");
  const summary = document.getElementById("hero-summary");
  const probReadout = document.getElementById("hero-prob-readout");
  const qualityTile = document.getElementById("kpi-quality-score");

  if (!latest) return;

  const st = latest.overall_status || "NORMAL";
  statusText.textContent = st;
  qualityTile.textContent = latest.quality_score != null ? Number(latest.quality_score).toFixed(2) : "—";
  probReadout.textContent = latest.overall_probability != null ? `p = ${Number(latest.overall_probability).toFixed(2)}` : "p = N/A";
  summary.textContent = latest.summary_text || "";
  document.getElementById("hero-meta-text").textContent = `${activePatient ? activePatient.patient_code : "CHB01"} · ${latest.filename || "Session"}`;
  document.getElementById("hero-window-counts").textContent = `${latest.normal_windows} normal · ${latest.seizure_windows} seizure · ${latest.uncertain_windows} uncertain`;

  if (st === "POSSIBLE SEIZURE ACTIVITY") {
    pill.className = "inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-seizure-container text-on-seizure-container border border-seizure font-label text-label-lg";
    headline.textContent = "Possible seizure activity";
  } else if (st === "UNCERTAIN") {
    pill.className = "inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-uncertain-container text-on-uncertain-container border border-uncertain font-label text-label-lg";
    headline.textContent = "Human review required";
  } else {
    pill.className = "inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-normal-container text-on-normal-container border border-normal font-label text-label-lg";
    headline.textContent = "All channels steady";
  }
}

function drawEegCanvas(preview) {
  const canvas = document.getElementById("eeg-canvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!preview || !preview.channels || !preview.channels.length) return;

  const chs = preview.channels;
  const rowH = canvas.height / chs.length;
  const colors = ["#059669", "#0D9488", "#16A34A", "#047857", "#0F766E", "#065F46"];

  chs.forEach((ch, idx) => {
    const samples = ch.samples;
    if (!samples.length) return;
    const min = Math.min(...samples);
    const max = Math.max(...samples);
    const span = Math.max(max - min, 1e-6);
    const yCenter = rowH * idx + rowH / 2;

    ctx.fillStyle = "#3B6255";
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.fillText(ch.name, 8, rowH * idx + 14);

    ctx.beginPath();
    ctx.strokeStyle = colors[idx % colors.length];
    ctx.lineWidth = 1.5;
    samples.forEach((val, i) => {
      const x = 68 + ((canvas.width - 80) * i) / Math.max(samples.length - 1, 1);
      const y = yCenter - ((val - (min + max) / 2) / span) * (rowH * 0.72);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}

function renderUncertainGallery() {
  const gallery = document.getElementById("uncertain-gallery");
  let items = [];
  if (state.lastAnalysis && state.lastAnalysis.segments) {
    items = state.lastAnalysis.segments.filter((s) => s.category === "UNCERTAIN");
  }
  if (!items.length) {
    items = [
      { id: null, segment_index: 0, start_sec: 0, end_sec: 4, quality_score: 0.41, probability: 0.54, quality_issues: ["Motion artefact"] },
      { id: null, segment_index: 1, start_sec: 4, end_sec: 8, quality_score: 0.22, probability: 0.49, quality_issues: ["Flat channel"] },
      { id: null, segment_index: 2, start_sec: 8, end_sec: 12, quality_score: 0.35, probability: 0.58, quality_issues: ["Clipping"] },
      { id: null, segment_index: 3, start_sec: 12, end_sec: 16, quality_score: 0.38, probability: 0.51, quality_issues: ["High-freq noise"] },
    ];
  }
  state.uncertainItems = items;
  document.getElementById("nav-uncertain-count").textContent = String(items.length);
  document.getElementById("qa-uncertain-count").textContent = String(items.length);

  gallery.innerHTML = items
    .map((item, idx) => {
      const active = idx === state.selectedUncertainIndex;
      const reason = (item.quality_issues && item.quality_issues[0]) || "Borderline score";
      return `
        <article data-uidx="${idx}" class="uncertain-card cursor-pointer bg-light-surface/80 backdrop-blur-md ${
        active ? "border-2 border-uncertain" : "border border-light-border"
      } rounded-lg p-4 flex flex-col gap-3">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <span class="font-mono text-mono-md text-light-on-surface">chb01_04 · Win #${item.segment_index + 1}</span>
            <span class="shrink-0 px-2.5 py-0.5 rounded-full bg-uncertain-container text-on-uncertain-container border border-uncertain font-label text-label-sm">${reason}</span>
          </div>
          <svg viewBox="0 0 260 64" class="w-full h-16 bg-light-background rounded border border-light-border p-1">
            <polyline fill="none" stroke="#D97706" stroke-width="1.6" points="5,32 30,28 55,12 80,54 105,10 130,56 155,18 180,46 210,30 255,32"></polyline>
          </svg>
          <div class="flex items-center justify-between font-mono text-mono-sm text-light-on-surface-muted tabular-nums">
            <span>Quality: ${Number(item.quality_score).toFixed(2)}</span>
            <span>p = ${item.probability != null ? Number(item.probability).toFixed(2) : "N/A"}</span>
          </div>
        </article>`;
    })
    .join("");

  gallery.querySelectorAll(".uncertain-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.selectedUncertainIndex = Number(card.dataset.uidx);
      renderUncertainGallery();
    });
  });

  const chosen = items[state.selectedUncertainIndex] || items[0];
  if (chosen) {
    document.getElementById("uncertain-drawer-title").textContent = `Segment Review: Win #${chosen.segment_index + 1}`;
    document.getElementById("uncertain-drawer-meta").textContent = `${chosen.start_sec}s–${chosen.end_sec}s · Quality ${Number(chosen.quality_score).toFixed(2)}`;
    document.getElementById("uncertain-drawer-desc").textContent =
      (chosen.quality_issues && chosen.quality_issues.join("; ")) ||
      "Signal quality or confidence fell into the UNCERTAIN band. Please review and label.";
  }
}

function renderAlerts() {
  const tbody = document.getElementById("alerts-tbody");
  tbody.innerHTML = state.alerts.length
    ? state.alerts
        .map(
          (a) => `
      <tr>
        <td class="px-4 py-3 font-mono text-mono-sm">${a.created_at}</td>
        <td class="px-4 py-3 font-label text-label-sm">${a.category}</td>
        <td class="px-4 py-3">${a.severity}</td>
        <td class="px-4 py-3 text-mono-sm">${a.notification_status}</td>
        <td class="px-4 py-3">${a.status}</td>
        <td class="px-4 py-3">
          ${
            a.status === "Active"
              ? `<button type="button" data-ack-id="${a.id}" class="ack-btn px-2.5 py-1 rounded bg-primary text-on-primary font-label text-label-sm">Acknowledge</button>`
              : `<span class="text-light-on-surface-muted text-label-sm">Ack'd by ${a.acknowledged_by || "user"}</span>`
          }
        </td>
      </tr>`
        )
        .join("")
    : `<tr><td colspan="6" class="px-4 py-4 text-center text-light-on-surface-muted">No alerts recorded.</td></tr>`;

  tbody.querySelectorAll(".ack-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await api(`/api/alerts/${btn.dataset.ackId}/acknowledge`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ acknowledged_by: state.user.username, note: "Acknowledged via Stitch UI" }),
      });
      await refreshAllData();
    });
  });

  const activeAlert = state.alerts.find((a) => a.status === "Active");
  const mobileBox = document.getElementById("mobile-alert-box");
  const mobilePill = document.getElementById("mobile-status-pill");
  const mobileHead = document.getElementById("mobile-headline");
  const mobileSub = document.getElementById("mobile-subtext");

  if (activeAlert) {
    mobileBox.className = "bg-light-surface border border-seizure rounded-lg p-4 text-center flex flex-col items-center gap-2";
    mobilePill.className = "inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-seizure-container text-on-seizure-container border border-seizure font-label text-label-sm";
    mobilePill.textContent = activeAlert.category;
    mobileHead.textContent = "Check on patient now";
    mobileSub.textContent = activeAlert.message;
  } else {
    mobileBox.className = "bg-light-surface border border-normal rounded-lg p-4 text-center flex flex-col items-center gap-2";
    mobilePill.className = "inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-normal-container text-on-normal-container border border-normal font-label text-label-sm";
    mobilePill.textContent = "NORMAL";
    mobileHead.textContent = "All steady";
    mobileSub.textContent = "No active caregiver alerts.";
  }
}

function renderHistory() {
  const tbody = document.getElementById("history-tbody");
  tbody.innerHTML = state.analyses.length
    ? state.analyses
        .map(
          (a) => `
      <tr>
        <td class="px-4 py-2.5">${a.id}</td><td class="px-4 py-2.5">${a.created_at}</td><td class="px-4 py-2.5">${a.filename || "—"}</td>
        <td class="px-4 py-2.5">${a.model_mode}</td><td class="px-4 py-2.5">${a.overall_status}</td>
        <td class="px-4 py-2.5">${a.overall_probability != null ? Number(a.overall_probability).toFixed(3) : "—"}</td>
        <td class="px-4 py-2.5">${a.quality_score}</td><td class="px-4 py-2.5">${a.total_windows}</td>
      </tr>`
        )
        .join("")
    : `<tr><td colspan="8" class="px-4 py-4 text-center text-light-on-surface-muted">No analyses saved yet.</td></tr>`;
}

async function refreshAllData() {
  const [patients, analyses, alerts, caps, evalRep, settings] = await Promise.all([
    api("/api/patients"),
    api("/api/analyses"),
    api("/api/alerts"),
    api("/api/capabilities"),
    api("/api/evaluation"),
    api("/api/settings"),
  ]);

  state.patients = patients;
  state.analyses = analyses;
  state.alerts = alerts;
  state.capabilities = caps;

  const pSelect = document.getElementById("patient-select");
  if (!state.activePatientId && patients.length) state.activePatientId = patients[0].id;
  pSelect.innerHTML = patients
    .map((p) => `<option value="${p.id}" ${p.id === state.activePatientId ? "selected" : ""}>${p.patient_code} — ${p.full_name}</option>`)
    .join("");

  const modelAvail = caps.model.model_available;
  document.getElementById("sidebar-model-pill").textContent = modelAvail ? `Trained: ${caps.model.model_name}` : "Demo data";
  document.getElementById("topbar-mode-badge").textContent = modelAvail ? "Trained ML Model" : "Research prototype";
  document.getElementById("settings-model-detail").textContent = caps.model.message || "";

  const nCaps = caps.notifications;
  document.getElementById("notif-caps-banner").textContent =
    `Email: ${nCaps.email_smtp ? "SMTP Ready" : "Local Demo"} · SMS: ${nCaps.sms_twilio ? "Twilio Ready" : "Local Demo"} · WhatsApp: ${nCaps.whatsapp_twilio ? "Twilio Ready" : "Local Demo"}`;

  if (evalRep && evalRep.available) {
    document.getElementById("kpi-roc-auc").textContent = Number(evalRep.roc_auc).toFixed(4);
    document.getElementById("eval-auc-pill").textContent = `ROC-AUC: ${Number(evalRep.roc_auc).toFixed(4)} · PR-AUC: ${Number(evalRep.pr_auc).toFixed(4)}`;
    document.getElementById("eval-meta-subtitle").textContent = `${evalRep.patients} patients · ${evalRep.windows.toLocaleString()} windows (${evalRep.seizure_windows.toLocaleString()} seizure)`;
    document.getElementById("eval-thresholds-tbody").innerHTML = evalRep.thresholds
      .map(
        (t) => `
      <tr>
        <td class="px-4 py-3 font-bold">${t.threshold.toFixed(1)}</td>
        <td class="px-4 py-3 text-on-normal-container">${t.tn.toLocaleString()}</td>
        <td class="px-4 py-3 text-on-seizure-container">${t.fp.toLocaleString()}</td>
        <td class="px-4 py-3 text-on-uncertain-container">${t.fn.toLocaleString()}</td>
        <td class="px-4 py-3 text-on-primary-container font-bold">${t.tp.toLocaleString()}</td>
        <td class="px-4 py-3">${t.precision != null ? t.precision.toFixed(2) : "—"}</td>
        <td class="px-4 py-3">${t.recall != null ? t.recall.toFixed(2) : "—"}</td>
        <td class="px-4 py-3">${t.f1 != null ? t.f1.toFixed(2) : "—"}</td>
      </tr>`
      )
      .join("");
  }

  document.getElementById("set-threshold").value = settings.seizure_threshold || "0.50";
  document.getElementById("set-margin").value = settings.uncertain_margin || "0.10";
  document.getElementById("set-sfreq").value = settings.default_sampling_rate || "256";
  document.getElementById("set-notch").value = settings.notch_hz || "50";

  renderHeroAndKpis();
  renderUncertainGallery();
  renderAlerts();
  renderHistory();
}

async function handleEegFileSelected(file) {
  state.currentFile = file;
  const fd = new FormData();
  fd.append("file", file);
  const info = await api("/api/inspect-eeg", { method: "POST", body: fd });
  document.getElementById("inspect-box").classList.remove("hidden");
  document.getElementById("insp-format").textContent = info.format.toUpperCase();
  document.getElementById("insp-samples").textContent = info.num_samples.toLocaleString();
  document.getElementById("insp-missing").textContent = info.total_missing.toLocaleString();
  document.getElementById("insp-sfreq").value = info.inferred_sfreq || 256;
  document.getElementById("insp-channels").innerHTML = info.channels
    .map((ch, idx) => `<option value="${ch}" ${idx < 4 ? "selected" : ""}>${ch}</option>`)
    .join("");
}

function initListeners() {
  renderRfFeatureBars();

  // Theme toggle (White & Green Glass <-> Dark Navy)
  document.getElementById("theme-toggle-btn").addEventListener("click", () => {
    const isDark = document.documentElement.classList.toggle("dark");
    document.getElementById("theme-label").textContent = isDark ? "Dark Navy" : "White & Green Glass";
    document.getElementById("theme-toggle-btn").classList.toggle("justify-start", isDark);
    document.getElementById("theme-toggle-btn").classList.toggle("justify-end", !isDark);
  });

  // Auth modal
  document.getElementById("open-auth-btn").addEventListener("click", () => {
    document.getElementById("auth-modal").classList.remove("hidden");
  });
  document.getElementById("close-auth-modal").addEventListener("click", () => {
    document.getElementById("auth-modal").classList.add("hidden");
  });
  document.getElementById("tab-signin-btn").addEventListener("click", () => {
    document.getElementById("signin-form").classList.remove("hidden");
    document.getElementById("register-form").classList.add("hidden");
  });
  document.getElementById("tab-register-btn").addEventListener("click", () => {
    document.getElementById("register-form").classList.remove("hidden");
    document.getElementById("signin-form").classList.add("hidden");
  });

  document.getElementById("signin-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await api("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: document.getElementById("login-username").value,
          password: document.getElementById("login-password").value,
        }),
      });
      state.user = res.user;
      document.getElementById("topbar-user-name").textContent = res.user.full_name;
      document.getElementById("topbar-user-role").textContent = res.user.role;
      document.getElementById("auth-modal").classList.add("hidden");
    } catch (err) {
      showAuthAlert(err.message, true);
    }
  });

  document.getElementById("register-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await api("/api/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          full_name: document.getElementById("reg-fullname").value,
          username: document.getElementById("reg-username").value,
          role: document.getElementById("reg-role").value,
          email: document.getElementById("reg-email").value,
          password: document.getElementById("reg-password").value,
        }),
      });
      showAuthAlert(res.message, false);
      document.getElementById("tab-signin-btn").click();
    } catch (err) {
      showAuthAlert(err.message, true);
    }
  });

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.jump));
  });
  document.getElementById("topbar-alert-btn").addEventListener("click", () => switchView("alerts"));

  document.getElementById("patient-select").addEventListener("change", (e) => {
    state.activePatientId = Number(e.target.value);
    renderHeroAndKpis();
  });

  document.getElementById("eeg-file-input").addEventListener("change", async (e) => {
    if (e.target.files[0]) await handleEegFileSelected(e.target.files[0]);
  });

  document.getElementById("load-demo-csv-btn").addEventListener("click", async () => {
    const sr = 256;
    const rows = ["time,Fp1-F7,F7-T7,T7-P7,P7-O1"];
    for (let i = 0; i < sr * 12; i++) {
      const t = i / sr;
      const spike = t >= 4 && t <= 9 ? 60 * Math.sin(2 * Math.PI * 3.1 * t) : 0;
      const c1 = (18 * Math.sin(2 * Math.PI * 9.5 * t) + spike).toFixed(3);
      const c2 = (15 * Math.cos(2 * Math.PI * 10 * t) + spike * 0.8).toFixed(3);
      const c3 = (16 * Math.sin(2 * Math.PI * 11 * t) + (t >= 9.5 ? 140 * Math.sin(2 * Math.PI * 48 * t) : 0)).toFixed(3);
      const c4 = (14 * Math.cos(2 * Math.PI * 9 * t)).toFixed(3);
      rows.push(`${t.toFixed(5)},${c1},${c2},${c3},${c4}`);
    }
    const blob = new Blob([rows.join("\n")], { type: "text/csv" });
    const file = new File([blob], "demo_stitch_test_256hz.csv", { type: "text/csv" });
    await handleEegFileSelected(file);
  });

  document.getElementById("run-analysis-btn").addEventListener("click", async () => {
    if (!state.currentFile) return;
    const chSel = Array.from(document.getElementById("insp-channels").selectedOptions).map((o) => o.value);
    const fd = new FormData();
    fd.append("file", state.currentFile);
    if (state.activePatientId) fd.append("patient_id", String(state.activePatientId));
    fd.append("sampling_rate", document.getElementById("insp-sfreq").value);
    fd.append("channels", chSel.join(","));
    fd.append("missing_strategy", document.getElementById("insp-missing-strategy").value);
    fd.append("bandpass_low", document.getElementById("insp-bp-low").value);
    fd.append("bandpass_high", document.getElementById("insp-bp-high").value);
    fd.append("notch_hz", document.getElementById("insp-notch").value);
    fd.append("created_by", state.user ? state.user.username : "demo");

    const res = await api("/api/analyze", { method: "POST", body: fd });
    state.lastAnalysis = res;
    document.getElementById("waveform-subtitle").textContent = `${res.filename} · ${res.sampling_rate} Hz · ${res.model_name}`;
    document.getElementById("analysis-result-badge").textContent = res.overall_status;
    drawEegCanvas(res.waveform_preview);

    document.getElementById("window-results-tbody").innerHTML = res.segments
      .map(
        (s) => `
      <tr>
        <td class="px-3 py-2">${s.segment_index + 1}</td>
        <td class="px-3 py-2">${s.start_sec}–${s.end_sec}</td>
        <td class="px-3 py-2 font-bold">${s.category}</td>
        <td class="px-3 py-2">${s.probability != null ? Number(s.probability).toFixed(3) : "—"}</td>
        <td class="px-3 py-2">${Number(s.quality_score).toFixed(2)}</td>
        <td class="px-3 py-2">${(s.quality_issues || []).join("; ") || "None"}</td>
      </tr>`
      )
      .join("");

    await refreshAllData();
  });

  async function submitUncertainDecision(decision) {
    const item = state.uncertainItems[state.selectedUncertainIndex];
    if (!item) return;
    if (item.id) {
      await api(`/api/segments/${item.id}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision, note: document.getElementById("uncertain-review-note").value }),
      });
    }
    state.selectedUncertainIndex = Math.min(state.selectedUncertainIndex + 1, Math.max(state.uncertainItems.length - 1, 0));
    renderUncertainGallery();
  }
  document.getElementById("btn-mark-normal").addEventListener("click", () => submitUncertainDecision("Marked Normal"));
  document.getElementById("btn-mark-seizure").addEventListener("click", () => submitUncertainDecision("Marked Seizure"));
  document.getElementById("btn-mark-skip").addEventListener("click", () => submitUncertainDecision("Skipped"));

  function updateSimUi(pct) {
    state.simPct = pct;
    document.getElementById("sim-scrubber").value = String(pct);
    document.getElementById("sim-progress-label").textContent = `${pct}%`;
    const remSec = Math.round(((100 - pct) / 100) * 7200);
    const hh = String(Math.floor(remSec / 3600)).padStart(2, "0");
    const mm = String(Math.floor((remSec % 3600) / 60)).padStart(2, "0");
    const ss = String(remSec % 60).padStart(2, "0");
    document.getElementById("sim-clock").textContent = `T-${hh}:${mm}:${ss}`;
    const isAlert = pct >= 90;
    document.getElementById("sim-status-text").textContent = isAlert ? "SEIZURE ALERT" : "NORMAL";
    const simPill = document.getElementById("sim-status-badge");
    const simCard = document.getElementById("sim-top-card");
    if (isAlert) {
      simPill.className = "inline-flex items-center gap-2 px-4 py-2 rounded-full bg-seizure-container text-on-seizure-container border border-seizure font-label text-label-lg";
      simCard.className = "bg-light-surface/80 backdrop-blur-md border-2 border-seizure rounded-lg p-5 flex flex-wrap items-center justify-between gap-4";
    } else {
      simPill.className = "inline-flex items-center gap-2 px-4 py-2 rounded-full bg-normal-container text-on-normal-container border border-normal font-label text-label-lg";
      simCard.className = "bg-light-surface/80 backdrop-blur-md border border-light-border rounded-lg p-5 flex flex-wrap items-center justify-between gap-4";
    }
    document.getElementById("sim-svg-lines").setAttribute("stroke", isAlert ? "#DC2626" : "#16A34A");
    document.getElementById("sim-wave-caption").textContent = isAlert ? "High-amplitude rhythmic spike-wave (Demo)" : "Resting alpha/beta rhythm (Demo)";
    document.getElementById("sim-push-text").textContent = isAlert
      ? "Sustained rhythmic spike-wave detected in Demo Replay. Log alert or notify caregiver."
      : "Monitoring normal baseline in Demo Replay.";
  }
  document.getElementById("sim-scrubber").addEventListener("input", (e) => updateSimUi(Number(e.target.value)));
  document.getElementById("sim-jump-alert-btn").addEventListener("click", () => updateSimUi(96));
  document.getElementById("sim-reset-btn").addEventListener("click", () => {
    clearInterval(state.simTimer);
    state.simTimer = null;
    document.getElementById("sim-play-label").textContent = "Play (300x)";
    updateSimUi(0);
  });
  document.getElementById("sim-play-btn").addEventListener("click", () => {
    if (state.simTimer) {
      clearInterval(state.simTimer);
      state.simTimer = null;
      document.getElementById("sim-play-label").textContent = "Play (300x)";
      return;
    }
    document.getElementById("sim-play-label").textContent = "Pause";
    state.simTimer = setInterval(() => {
      if (state.simPct >= 100) {
        clearInterval(state.simTimer);
        state.simTimer = null;
        document.getElementById("sim-play-label").textContent = "Play (300x)";
        return;
      }
      updateSimUi(state.simPct + 2);
    }, 250);
  });
  document.getElementById("sim-log-alert-btn").addEventListener("click", async () => {
    await api("/api/alerts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        patient_id: state.activePatientId,
        segment_label: "2h Demo Simulation",
        category: "POSSIBLE SEIZURE ACTIVITY",
        severity: "High",
        message: "Demo simulation threshold crossed at T-00:00:08.",
        channel: "Local Demo Log",
      }),
    });
    await refreshAllData();
    switchView("alerts");
  });

  document.getElementById("trigger-test-alert-btn").addEventListener("click", async () => {
    await api("/api/alerts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        patient_id: state.activePatientId,
        segment_label: "Manual Stitch Check",
        category: "POSSIBLE SEIZURE ACTIVITY",
        severity: "High",
        message: "Manual caregiver alert triggered from Stitch UI.",
        channel: "Local Demo Log",
      }),
    });
    await refreshAllData();
  });
  document.getElementById("mobile-ack-btn").addEventListener("click", async () => {
    const activeAlert = state.alerts.find((a) => a.status === "Active");
    if (!activeAlert) return;
    await api(`/api/alerts/${activeAlert.id}/acknowledge`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ acknowledged_by: state.user.username, note: "Ack'd from Mobile View" }),
    });
    await refreshAllData();
  });

  document.getElementById("patient-create-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const res = await api("/api/patients", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        patient_code: document.getElementById("p-code").value,
        full_name: document.getElementById("p-name").value,
        age: document.getElementById("p-age").value ? Number(document.getElementById("p-age").value) : null,
        sex: document.getElementById("p-sex").value,
        diagnosis_notes: document.getElementById("p-notes").value,
        owner_username: state.user.username,
      }),
    });
    state.activePatientId = res.patient_id;
    e.target.reset();
    await refreshAllData();
  });

  document.getElementById("caregiver-create-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await api("/api/caregivers", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        full_name: document.getElementById("cg-name").value,
        relationship: document.getElementById("cg-rel").value,
        phone: document.getElementById("cg-phone").value,
        email: document.getElementById("cg-email").value,
        preferred_channel: document.getElementById("cg-channel").value,
        patient_id: state.activePatientId,
        is_primary: true,
      }),
    });
    e.target.reset();
    await refreshAllData();
  });

  document.getElementById("export-history-csv-btn").addEventListener("click", () => {
    const rows = [["ID", "Timestamp", "File", "Mode", "Status", "Probability", "Quality", "Windows"]];
    state.analyses.forEach((a) =>
      rows.push([a.id, a.created_at, a.filename || "", a.model_mode, a.overall_status, a.overall_probability ?? "", a.quality_score, a.total_windows])
    );
    const blob = new Blob([rows.map((r) => r.join(",")).join("\n")], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "neuromitra_analysis_history.csv";
    a.click();
  });

  document.getElementById("settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await api("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        updates: {
          seizure_threshold: document.getElementById("set-threshold").value,
          uncertain_margin: document.getElementById("set-margin").value,
          default_sampling_rate: document.getElementById("set-sfreq").value,
          notch_hz: document.getElementById("set-notch").value,
        },
      }),
    });
    document.getElementById("settings-saved-msg").classList.remove("hidden");
  });

  refreshAllData().catch((err) => console.error("Initial load error:", err));
}

document.addEventListener("DOMContentLoaded", initListeners);
