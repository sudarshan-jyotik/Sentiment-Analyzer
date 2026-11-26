const DEFAULT_API_URL =
  window.SENTIMENT_API_URL ||
  localStorage.getItem("sentiment_api_url") ||
  (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1"
    ? "http://localhost:8000"
    : "https://sentiment-analyzer-1-7vai.onrender.com");

let apiUrl = normalizeUrl(DEFAULT_API_URL);
let lastBatchResults = [];

const COLORS = {
  positive: "#22c55e",
  neutral: "#94a3b8",
  negative: "#ef4444",
  praise: "#22c55e",
  complaint: "#ef4444",
  query: "#3b82f6",
  feedback: "#f59e0b",
};

function normalizeUrl(url) {
  return (url || "").trim().replace(/\/+$/, "");
}

function el(id) {
  return document.getElementById(id);
}

// ── Tabs ─────────────────────────────────────────────────────────────────
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    el(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "analytics") {
      loadAnalytics();
    }
  });
});

// ── Settings Drawer ──────────────────────────────────────────────────────
el("api-url-input").value = apiUrl;

el("toggle-settings-btn").addEventListener("click", () => {
  el("settings-drawer").classList.toggle("hidden");
});

el("save-api-url-btn").addEventListener("click", () => {
  const next = normalizeUrl(el("api-url-input").value);
  if (!next) return;
  apiUrl = next;
  localStorage.setItem("sentiment_api_url", apiUrl);
  checkHealth();
});

el("reset-api-url-btn").addEventListener("click", () => {
  localStorage.removeItem("sentiment_api_url");
  apiUrl =
    window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1"
      ? "http://localhost:8000"
      : "https://sentiment-analyzer-1-7vai.onrender.com";
  el("api-url-input").value = apiUrl;
  checkHealth();
});

// ── Health Check ─────────────────────────────────────────────────────────
async function checkHealth() {
  const pill = el("api-status-pill");
  const txt = el("api-status-text");
  pill.className = "status-pill status-checking";
  txt.textContent = "Checking API...";

  try {
    const res = await fetch(`${apiUrl}/api/v1/health`, {
      signal: AbortSignal.timeout(15000),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (data.model_loaded) {
      pill.className = "status-pill status-ok";
      txt.textContent = `API Online (${data.device || "cpu"})`;
    } else {
      pill.className = "status-pill status-warn";
      txt.textContent = "API Online (model loading)";
    }
  } catch (err) {
    pill.className = "status-pill status-err";
    txt.textContent = "API Offline / Sleeping";
  }
}

// ── Single Analysis ──────────────────────────────────────────────────────
const singleTextEl = el("single-text");
function updateCharCount() {
  el("char-count").textContent = `${singleTextEl.value.length} / 5000`;
}
singleTextEl.addEventListener("input", updateCharCount);
updateCharCount();

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    singleTextEl.value = chip.dataset.sample;
    updateCharCount();
  });
});

function renderBars(container, scoreMap, isCount = false) {
  container.innerHTML = "";
  const entries = Object.entries(scoreMap || {});
  if (!entries.length) {
    container.innerHTML = `<p class="hint">No data available yet.</p>`;
    return;
  }
  const maxVal = isCount ? Math.max(...entries.map(([, v]) => v), 1) : 1;

  for (const [label, val] of entries) {
    const pct = Math.min(100, Math.max(0, (val / maxVal) * 100));
    const color = COLORS[label] || "#14b8a6";
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span class="bar-label">${escapeHtml(label)}</span>
      <div class="bar-track">
        <div class="bar-fill" style="width:${pct.toFixed(1)}%; background:${color};"></div>
      </div>
      <span class="bar-val">${isCount ? val : (val * 100).toFixed(1) + "%"}</span>
    `;
    container.appendChild(row);
  }
}

el("analyze-btn").addEventListener("click", async () => {
  const text = singleTextEl.value.trim();
  const errBox = el("single-error");
  errBox.classList.add("hidden");
  if (!text) {
    errBox.textContent = "Please enter some text to analyze.";
    errBox.classList.remove("hidden");
    return;
  }

  const btn = el("analyze-btn");
  btn.disabled = true;
  btn.textContent = "Analyzing...";

  try {
    const res = await fetch(`${apiUrl}/api/v1/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        language: el("language-select").value,
      }),
      signal: AbortSignal.timeout(60000),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Request failed (${res.status})`);
    }

    const payload = await res.json();
    const r = payload.result;

    el("res-sentiment").textContent = capitalize(r.sentiment);
    el("res-sentiment").style.color = COLORS[r.sentiment] || "inherit";
    el("res-sentiment-conf").textContent = `${(r.sentiment_confidence * 100).toFixed(1)}% confidence`;

    el("res-intent").textContent = capitalize(r.intent);
    el("res-intent-conf").textContent = `${(r.intent_confidence * 100).toFixed(1)}% confidence`;

    el("res-lang").textContent = (r.language || "unknown").toUpperCase();
    el("res-speed").textContent = `${Math.round(payload.processing_time_ms)} ms`;

    renderBars(el("sentiment-bars"), r.sentiment_scores, false);
    renderBars(el("intent-bars"), r.intent_scores, false);

    el("single-results").classList.remove("hidden");
  } catch (err) {
    errBox.textContent = `Could not analyze text: ${err.message}. Check API URL or wait for Render cold start.`;
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze Text ▶";
  }
});

// ── Batch Processing ─────────────────────────────────────────────────────
const batchTextEl = el("batch-texts");
function getBatchLines() {
  return batchTextEl.value
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);
}
function updateBatchCount() {
  const n = getBatchLines().length;
  el("batch-line-count").textContent = `${n} text${n === 1 ? "" : "s"} (max 500)`;
}
batchTextEl.addEventListener("input", updateBatchCount);
updateBatchCount();

el("batch-file-input").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const content = await file.text();
  const lines = content
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (file.name.toLowerCase().endsWith(".csv") && lines.length > 1 && lines[0].toLowerCase().includes("text")) {
    lines.shift();
  }
  batchTextEl.value = lines.slice(0, 500).join("\n");
  updateBatchCount();
});

el("batch-submit-btn").addEventListener("click", async () => {
  const texts = getBatchLines();
  const statusBox = el("batch-status-box");
  statusBox.className = "alert alert-info";
  statusBox.classList.remove("hidden");

  if (!texts.length || texts.length > 500) {
    statusBox.className = "alert alert-error";
    statusBox.textContent = "Please provide between 1 and 500 non-empty lines.";
    return;
  }

  const btn = el("batch-submit-btn");
  btn.disabled = true;
  statusBox.textContent = `Submitting ${texts.length} texts...`;

  try {
    const res = await fetch(`${apiUrl}/api/v1/batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texts }),
      signal: AbortSignal.timeout(60000),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Batch submit failed (${res.status})`);
    }
    const job = await res.json();
    statusBox.textContent = `Job ${job.job_id} queued (${job.status}). Polling for results...`;

    for (let attempt = 0; attempt < 60; attempt++) {
      await new Promise((r) => setTimeout(r, 1500));
      const pollRes = await fetch(`${apiUrl}/api/v1/batch/${job.job_id}`, {
        signal: AbortSignal.timeout(30000),
      });
      if (!pollRes.ok) throw new Error(`Poll failed (${pollRes.status})`);
      const poll = await pollRes.json();

      statusBox.textContent = `Job ${job.job_id}: ${poll.status} (${poll.progress}%)`;

      if (poll.status === "success") {
        lastBatchResults = poll.results || [];
        renderBatchTable(lastBatchResults);
        statusBox.textContent = `Completed ${lastBatchResults.length} texts successfully.`;
        break;
      }
      if (poll.status === "failure") {
        throw new Error(poll.error || "Batch job failed");
      }
    }
  } catch (err) {
    statusBox.className = "alert alert-error";
    statusBox.textContent = `Batch error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

function renderBatchTable(results) {
  el("batch-total-count").textContent = results.length;
  const tbody = el("batch-tbody");
  tbody.innerHTML = "";
  results.forEach((r, idx) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${idx + 1}</td>
      <td>${escapeHtml(r.text)}</td>
      <td>${escapeHtml((r.language || "—").toUpperCase())}</td>
      <td><span class="badge badge-${escapeHtml(r.sentiment)}">${escapeHtml(r.sentiment)}</span></td>
      <td>${(r.sentiment_confidence * 100).toFixed(1)}%</td>
      <td><span class="badge badge-${escapeHtml(r.intent)}">${escapeHtml(r.intent)}</span></td>
      <td>${(r.intent_confidence * 100).toFixed(1)}%</td>
    `;
    tbody.appendChild(tr);
  });
  el("batch-results-card").classList.remove("hidden");
}

el("export-csv-btn").addEventListener("click", () => {
  if (!lastBatchResults.length) return;
  const header = ["text", "language", "sentiment", "sentiment_confidence", "intent", "intent_confidence"];
  const rows = lastBatchResults.map((r) =>
    [
      `"${(r.text || "").replace(/"/g, '""')}"`,
      r.language || "",
      r.sentiment,
      r.sentiment_confidence,
      r.intent,
      r.intent_confidence,
    ].join(",")
  );
  const blob = new Blob([[header.join(","), ...rows].join("\n")], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "sentiment_batch_results.csv";
  a.click();
});

// ── Analytics ────────────────────────────────────────────────────────────
el("analytics-days").addEventListener("change", loadAnalytics);
el("refresh-analytics-btn").addEventListener("click", loadAnalytics);

async function loadAnalytics() {
  const days = el("analytics-days").value;
  const errBox = el("analytics-error");
  errBox.classList.add("hidden");

  try {
    const res = await fetch(`${apiUrl}/api/v1/analytics?days=${days}`, {
      signal: AbortSignal.timeout(30000),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    el("kpi-total").textContent = (data.total_analyzed || 0).toLocaleString();
    el("kpi-conf").textContent = `${((data.avg_confidence || 0) * 100).toFixed(1)}%`;
    el("kpi-langs").textContent = (data.top_languages || []).length;

    const sentEntries = Object.entries(data.sentiment_distribution || {});
    const topSent = sentEntries.sort((a, b) => b[1] - a[1])[0]?.[0] || "—";
    el("kpi-top-sent").textContent = capitalize(topSent);

    renderBars(el("analytics-sentiment"), data.sentiment_distribution || {}, true);
    renderBars(el("analytics-intent"), data.intent_distribution || {}, true);

    const langMap = {};
    for (const item of data.top_languages || []) {
      langMap[item.language] = item.count;
    }
    renderBars(el("analytics-languages"), langMap, true);
  } catch (err) {
    errBox.textContent = `Could not load analytics: ${err.message}`;
    errBox.classList.remove("hidden");
  }
}

function capitalize(str) {
  if (!str || str === "—") return "—";
  return str.charAt(0).toUpperCase() + str.slice(1);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

checkHealth();

