const OFFLINE_KEY = "roadguard_offline_queue_v1";

const state = {
  reports: [],
  stats: null,
  markers: new Map(),
  zoneLayers: [],
  map: null,
  wsDash: null,
  wsDetect: null,
  stream: null,
  scanning: false,
  inFlight: false,
  frameTimer: null,
  fpsWindow: [],
  gps: { lat: null, lon: null, accuracy: null },
  simStep: 0,
  gpsWatchId: null,
};

function wsUrl(path) {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}${path}`;
}

function showToast(message) {
  const box = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = message;
  box.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

function severityColor(sev) {
  if (sev === "severe") return "#ef4444";
  if (sev === "moderate") return "#f59e0b";
  return "#10b981";
}

function formatTime(iso) {
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso || "";
  }
}

/* ---------------- TABS ---------------- */
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "dashboard" && state.map) {
      setTimeout(() => state.map.invalidateSize(), 120);
    }
  });
});

/* ---------------- MAP & DASHBOARD ---------------- */
function initMap() {
  state.map = L.map("map").setView([21.1458, 79.0882], 14);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(state.map);
}

function renderKPIs(stats) {
  if (!stats) return;
  document.getElementById("kpi-total").textContent = stats.total ?? 0;
  document.getElementById("kpi-pothole").textContent = stats.pothole ?? 0;
  document.getElementById("kpi-crack").textContent = stats.crack ?? 0;
  document.getElementById("kpi-severe").textContent = stats.severe ?? 0;
  const h = stats.road_health || { index: 100, color: "#10b981" };
  const healthEl = document.getElementById("kpi-health");
  healthEl.textContent = `${h.index} / 100 (${h.tier || "Good"})`;
  healthEl.style.color = h.color;
}

function renderRoadZones(stats) {
  state.zoneLayers.forEach((l) => l.remove());
  state.zoneLayers = [];
  if (!state.map || !stats || !document.getElementById("toggle-zones").checked) return;

  for (const z of stats.road_zones || []) {
    const circle = L.circle([z.latitude, z.longitude], {
      radius: 45,
      color: z.health.color,
      fillColor: z.health.color,
      fillOpacity: 0.2,
      weight: 1.5,
    }).bindTooltip(`Road Zone: ${z.health.tier} (${z.health.index}/100) • ${z.count} defects`);
    circle.addTo(state.map);
    state.zoneLayers.push(circle);
  }
}

function filteredReports() {
  const cls = document.getElementById("filter-class").value;
  const sev = document.getElementById("filter-severity").value;
  return state.reports.filter((r) => {
    if (cls !== "all" && r.class_name !== cls) return false;
    if (sev !== "all" && r.severity !== sev) return false;
    return true;
  });
}

function renderMapAndFeed() {
  const items = filteredReports();
  state.markers.forEach((m) => m.remove());
  state.markers.clear();

  const bounds = [];
  for (const r of items) {
    if (r.latitude == null || r.longitude == null) continue;
    const marker = L.circleMarker([r.latitude, r.longitude], {
      radius: r.severity === "severe" ? 9 : 7,
      color: "#ffffff",
      weight: 1.5,
      fillColor: severityColor(r.severity),
      fillOpacity: 0.92,
    });
    marker.on("click", () => openReportModal(r));
    marker.addTo(state.map);
    state.markers.set(r.id, marker);
    bounds.push([r.latitude, r.longitude]);
  }

  if (bounds.length > 0 && state.markers.size === bounds.length && !state.mapFocusedOnce) {
    state.map.fitBounds(bounds, { padding: [36, 36], maxZoom: 16 });
    state.mapFocusedOnce = true;
  }

  const feed = document.getElementById("reports-feed");
  document.getElementById("feed-count").textContent = `${items.length} shown`;
  if (items.length === 0) {
    feed.innerHTML = `<p class="empty-state">No matching detections yet.</p>`;
    return;
  }

  feed.innerHTML = "";
  for (const r of items.slice(0, 60)) {
    const row = document.createElement("div");
    row.className = "feed-item";
    row.innerHTML = `
      <img class="feed-thumb" src="${r.image_url || ""}" alt="${r.class_name}" />
      <div class="feed-meta">
        <div>
          <strong>${r.class_name.toUpperCase()}</strong>
          <span class="sev-badge sev-${r.severity}">${r.severity}</span>
        </div>
        <span class="muted">Conf ${(r.confidence * 100).toFixed(0)}% • Area ${r.mask_area_pct}%</span>
        <span class="muted">${r.latitude != null ? `${r.latitude.toFixed(5)}, ${r.longitude.toFixed(5)}` : "No GPS"}</span>
        <span class="muted">${formatTime(r.created_at)}</span>
      </div>
    `;
    row.addEventListener("click", () => {
      if (r.latitude != null && r.longitude != null) {
        state.map.setView([r.latitude, r.longitude], 17);
      }
      openReportModal(r);
    });
    feed.appendChild(row);
  }
}

function openReportModal(r) {
  const modal = document.getElementById("report-modal");
  document.getElementById("modal-img").src = r.image_url || "";
  document.getElementById("modal-body").innerHTML = `
    <div><strong>#${r.id} — ${r.class_name.toUpperCase()}</strong> <span class="sev-badge sev-${r.severity}">${r.severity}</span></div>
    <div>Confidence: <strong>${(r.confidence * 100).toFixed(1)}%</strong> | Mask Area: <strong>${r.mask_area_pct}%</strong> | Score: <strong>${r.severity_score}/100</strong></div>
    <div>GPS: <strong>${r.latitude != null ? `${r.latitude.toFixed(6)}, ${r.longitude.toFixed(6)}` : "Unavailable"}</strong></div>
    <div>Recorded: <strong>${formatTime(r.created_at)}</strong> (${r.source})</div>
    <div>Status: <strong>${r.status.toUpperCase()}</strong></div>
    <div style="display:flex; gap:8px; margin-top:6px;">
      <button class="btn btn-secondary" onclick="updateReportStatus(${r.id}, 'verified')">Mark Verified</button>
      <button class="btn btn-primary" onclick="updateReportStatus(${r.id}, 'resolved')">Mark Resolved</button>
    </div>
  `;
  modal.classList.remove("hidden");
}

window.updateReportStatus = async function (id, status) {
  const res = await fetch(`/api/reports/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });
  if (res.ok) {
    document.getElementById("report-modal").classList.add("hidden");
    showToast(`Report #${id} marked ${status}`);
  }
};

document.getElementById("modal-close").addEventListener("click", () => {
  document.getElementById("report-modal").classList.add("hidden");
});

document.getElementById("filter-class").addEventListener("change", renderMapAndFeed);
document.getElementById("filter-severity").addEventListener("change", renderMapAndFeed);
document.getElementById("toggle-zones").addEventListener("change", () => renderRoadZones(state.stats));

/* ---------------- WEBSOCKET DASHBOARD ---------------- */
function connectDashboardWS() {
  const badge = document.getElementById("ws-badge");
  const ws = new WebSocket(wsUrl("/ws/dashboard"));
  state.wsDash = ws;

  ws.onopen = () => {
    badge.className = "pill pill-ok";
    badge.textContent = "Live Sync";
  };

  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === "init") {
      state.reports = msg.reports || [];
      state.stats = msg.stats;
    } else if (msg.type === "report_created") {
      state.reports.unshift(msg.report);
      state.stats = msg.stats;
      showToast(`New ${msg.report.class_name} (${msg.report.severity}) pinned on map!`);
      if (msg.report.latitude != null && msg.report.longitude != null) {
        state.map.panTo([msg.report.latitude, msg.report.longitude]);
      }
    } else if (msg.type === "report_updated") {
      state.reports = state.reports.map((r) => (r.id === msg.report.id ? msg.report : r));
      state.stats = msg.stats;
    }
    renderKPIs(state.stats);
    renderRoadZones(state.stats);
    renderMapAndFeed();
  };

  ws.onclose = () => {
    badge.className = "pill pill-warn";
    badge.textContent = "Reconnecting...";
    setTimeout(connectDashboardWS, 2500);
  };
}

async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    const el = document.getElementById("model-badge");
    if (data.model_loaded) {
      el.className = "pill pill-ok";
      el.textContent = "Model: Ready";
    } else {
      el.className = "pill pill-err";
      el.textContent = "Model: Missing Weights";
    }
  } catch {
    // ignore
  }
}

/* ---------------- GPS & OFFLINE QUEUE ---------------- */
function startGPS() {
  const hud = document.getElementById("hud-gps");
  if (!("geolocation" in navigator)) {
    hud.textContent = "GPS: Unsupported";
    return;
  }
  state.gpsWatchId = navigator.geolocation.watchPosition(
    (pos) => {
      state.gps.lat = pos.coords.latitude;
      state.gps.lon = pos.coords.longitude;
      state.gps.accuracy = Math.round(pos.coords.accuracy);
      hud.textContent = `GPS: ${state.gps.lat.toFixed(5)}, ${state.gps.lon.toFixed(5)} (±${state.gps.accuracy}m)`;
    },
    () => {
      hud.textContent = "GPS: Permission needed / Unavailable";
    },
    { enableHighAccuracy: true, maximumAge: 2000, timeout: 10000 }
  );
}

function activeCoords() {
  if (document.getElementById("opt-sim-gps").checked) {
    state.simStep += 1;
    const lat = 21.1458 + state.simStep * 0.00012;
    const lon = 79.0882 + state.simStep * 0.00008;
    document.getElementById("hud-gps").textContent = `GPS (Sim): ${lat.toFixed(5)}, ${lon.toFixed(5)}`;
    return { lat, lon, accuracy: 5 };
  }
  return state.gps;
}

function loadOfflineQueue() {
  try {
    return JSON.parse(localStorage.getItem(OFFLINE_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveOfflineQueue(items) {
  localStorage.setItem(OFFLINE_KEY, JSON.stringify(items));
  const btn = document.getElementById("sync-offline-btn");
  document.getElementById("offline-count").textContent = items.length;
  btn.classList.toggle("hidden", items.length === 0);
}

async function syncOfflineQueue() {
  const items = loadOfflineQueue();
  if (items.length === 0 || !navigator.onLine) return;
  try {
    const res = await fetch("/api/reports/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items }),
    });
    if (res.ok) {
      const data = await res.json();
      saveOfflineQueue([]);
      showToast(`Synced ${data.synced_count} offline report(s) (${data.skipped_count} deduplicated)`);
    }
  } catch {
    showToast("Offline sync postponed — still offline");
  }
}

document.getElementById("sync-offline-btn").addEventListener("click", syncOfflineQueue);
window.addEventListener("online", syncOfflineQueue);

/* ---------------- LIVE CAMERA SCANNER ---------------- */
const videoEl = document.getElementById("cam-video");
const canvasEl = document.getElementById("cam-overlay");
const captureCanvas = document.createElement("canvas");

function appendScannerLog(text) {
  const log = document.getElementById("scanner-log");
  const item = document.createElement("div");
  item.className = "log-entry";
  item.textContent = `${new Date().toLocaleTimeString()} — ${text}`;
  log.prepend(item);
  while (log.children.length > 25) log.lastChild.remove();
}

function drawLiveOverlay(detections, imgW, imgH) {
  const rect = videoEl.getBoundingClientRect();
  canvasEl.width = rect.width || imgW;
  canvasEl.height = rect.height || imgH;
  const ctx = canvasEl.getContext("2d");
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);

  for (const det of detections || []) {
    const color = det.class_name === "pothole" ? "#ef4444" : "#f59e0b";
    if (det.polygon && det.polygon.length >= 3) {
      ctx.beginPath();
      det.polygon.forEach(([nx, ny], idx) => {
        const px = nx * canvasEl.width;
        const py = ny * canvasEl.height;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = det.class_name === "pothole" ? "rgba(239,68,68,0.34)" : "rgba(245,158,11,0.34)";
      ctx.fill();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = color;
      ctx.stroke();
    }

    const [x1, y1, x2, y2] = det.bbox_xyxy;
    const sx = canvasEl.width / imgW;
    const sy = canvasEl.height / imgH;
    const bx = x1 * sx;
    const by = y1 * sy;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(bx, by, (x2 - x1) * sx, (y2 - y1) * sy);

    const label = `${det.class_name} ${(det.confidence * 100).toFixed(0)}% [${det.severity.toUpperCase()}]`;
    ctx.font = "bold 12px sans-serif";
    const tw = ctx.measureText(label).width + 10;
    ctx.fillStyle = color;
    ctx.fillRect(bx, Math.max(0, by - 20), tw, 20);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, bx + 5, Math.max(14, by - 5));
  }
}

function sendNextFrame() {
  if (!state.scanning || state.inFlight) return;
  if (!state.wsDetect || state.wsDetect.readyState !== WebSocket.OPEN) return;
  if (videoEl.videoWidth === 0) return;

  captureCanvas.width = 480;
  captureCanvas.height = Math.round((videoEl.videoHeight / videoEl.videoWidth) * 480);
  const cctx = captureCanvas.getContext("2d");
  cctx.drawImage(videoEl, 0, 0, captureCanvas.width, captureCanvas.height);

  const coords = activeCoords();
  state.inFlight = true;
  state.wsDetect.send(
    JSON.stringify({
      frame_b64: captureCanvas.toDataURL("image/jpeg", 0.72),
      latitude: coords.lat,
      longitude: coords.lon,
      gps_accuracy: coords.accuracy,
      auto_report: document.getElementById("opt-auto-report").checked,
      blur_privacy: document.getElementById("opt-blur").checked,
      conf: parseFloat(document.getElementById("opt-conf").value),
    })
  );
}

document.getElementById("opt-conf").addEventListener("input", (e) => {
  document.getElementById("conf-val").textContent = parseFloat(e.target.value).toFixed(2);
});

document.getElementById("btn-start-cam").addEventListener("click", async () => {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    videoEl.srcObject = state.stream;
    startGPS();

    state.wsDetect = new WebSocket(wsUrl("/ws/detect"));
    state.wsDetect.onopen = () => {
      state.scanning = true;
      state.inFlight = false;
      document.getElementById("btn-start-cam").classList.add("hidden");
      document.getElementById("btn-stop-cam").classList.remove("hidden");
      appendScannerLog("Live stream started.");
      state.frameTimer = setInterval(sendNextFrame, 60);
    };

    state.wsDetect.onmessage = (evt) => {
      state.inFlight = false;
      const data = JSON.parse(evt.data);
      if (data.error) {
        appendScannerLog(data.error);
        return;
      }

      const now = performance.now();
      state.fpsWindow = state.fpsWindow.filter((t) => now - t <= 1000);
      state.fpsWindow.push(now);
      document.getElementById("hud-fps").textContent = `FPS: ${state.fpsWindow.length.toFixed(1)}`;
      document.getElementById("hud-ms").textContent = `Latency: ${data.inference_ms} ms`;

      drawLiveOverlay(data.detections, data.image_width, data.image_height);

      const dedupBanner = document.getElementById("hud-dedup");
      if (data.report_event) {
        dedupBanner.classList.remove("hidden");
        dedupBanner.textContent = `Reported #${data.report_event.id}: ${data.report_event.class_name} (${data.report_event.severity})`;
        appendScannerLog(`Reported #${data.report_event.id} ${data.report_event.class_name} [${data.report_event.severity}]`);
      } else if (data.dedup_info && data.dedup_info.is_duplicate) {
        dedupBanner.classList.remove("hidden");
        dedupBanner.textContent = `Deduplicated: ${data.dedup_info.reason}`;
      }
    };

    state.wsDetect.onclose = () => {
      state.inFlight = false;
      if (state.scanning) appendScannerLog("Stream disconnected — use Save Offline Snapshot if signal dropped.");
    };
  } catch (err) {
    showToast(`Camera error: ${err.message}`);
  }
});

document.getElementById("btn-stop-cam").addEventListener("click", () => {
  state.scanning = false;
  clearInterval(state.frameTimer);
  if (state.wsDetect) state.wsDetect.close();
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  const ctx = canvasEl.getContext("2d");
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
  document.getElementById("btn-start-cam").classList.remove("hidden");
  document.getElementById("btn-stop-cam").classList.add("hidden");
  appendScannerLog("Live camera stopped.");
});

document.getElementById("btn-offline-snap").addEventListener("click", () => {
  if (!videoEl.videoWidth) {
    showToast("Start the camera first to capture an offline snapshot.");
    return;
  }
  captureCanvas.width = 640;
  captureCanvas.height = Math.round((videoEl.videoHeight / videoEl.videoWidth) * 640);
  captureCanvas.getContext("2d").drawImage(videoEl, 0, 0, captureCanvas.width, captureCanvas.height);
  const coords = activeCoords();
  const queue = loadOfflineQueue();
  queue.push({
    image_base64: captureCanvas.toDataURL("image/jpeg", 0.82),
    latitude: coords.lat,
    longitude: coords.lon,
    gps_accuracy: coords.accuracy,
    created_at: new Date().toISOString(),
    blur_privacy: document.getElementById("opt-blur").checked,
  });
  saveOfflineQueue(queue);
  appendScannerLog(`Saved offline snapshot (#${queue.length} queued).`);
  showToast("Snapshot queued locally for sync when online.");
});

/* ---------------- IMAGE UPLOAD (/predict) ---------------- */
document.getElementById("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = document.getElementById("upload-file");
  if (!fileInput.files.length) return;

  const form = new FormData();
  form.append("file", fileInput.files[0]);
  const lat = document.getElementById("upload-lat").value;
  const lon = document.getElementById("upload-lon").value;
  if (lat) form.append("latitude", lat);
  if (lon) form.append("longitude", lon);
  form.append("save_report", document.getElementById("upload-save").checked);
  form.append("blur_privacy", document.getElementById("upload-blur").checked);

  const btn = document.getElementById("btn-predict");
  btn.disabled = true;
  btn.textContent = "Running...";
  try {
    const res = await fetch("/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.detail || "Prediction failed");
      return;
    }
    const wrap = document.getElementById("upload-preview-wrap");
    wrap.innerHTML = `<img src="data:image/jpeg;base64,${data.annotated_image_base64}" alt="Predicted masks" />`;
    const jsonBox = document.getElementById("upload-json");
    const { annotated_image_base64, ...summary } = data;
    jsonBox.textContent = JSON.stringify(summary, null, 2);
    jsonBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Segmentation";
  }
});

/* ---------------- BOOT ---------------- */
initMap();
checkHealth();
connectDashboardWS();
saveOfflineQueue(loadOfflineQueue());
