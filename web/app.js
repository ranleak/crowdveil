/* crowdveil UI */
const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

const state = {
  jobId: new URLSearchParams(location.search).get("job_id") || null,
  data: null,
  pollTimer: null,
  mergingWithId: null,
  blurChecked: new Set(),
};

const BASE = "";
const api = {
  async json(path, opts = {}) {
    const res = await fetch(BASE + path, {
      ...opts,
      headers: {
        "Authorization": authHeader(),
        "Content-Type": opts.body ? (opts.body instanceof FormData ? "" : "application/json") : "",
        ...(opts.headers || {}),
      },
    });
    if (res.status === 401) { showAuthError(); throw new Error("unauthorized"); }
    if (!res.ok) {
      let detail = res.statusText;
      try { const j = await res.json(); detail = j.detail || detail; } catch (e) {}
      throw new Error(detail);
    }
    if (res.status === 204) return null;
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) return res.json();
    return res.text();
  },
  async upload(file) {
    const fd = new FormData();
    fd.append("file", file);
    return this.json("/api/jobs", { method: "POST", body: fd });
  },
};

function authHeader() {
  const saved = sessionStorage.getItem("cw_key");
  return saved ? `Bearer ${saved}` : "";
}

/* Blob-URL media loading: browsers cannot send the Authorization header on
   <img>/<video> elements, so when an API key is configured we fetch the
   protected media ourselves and hand the element an object URL instead. */
const MEDIA_BLOBS = new Map();  // url -> objectURL
function revokeThumbUrl(url) {
  const blob = MEDIA_BLOBS.get(url);
  if (blob) { URL.revokeObjectURL(blob); MEDIA_BLOBS.delete(url); }
}
async function fetchMediaBlobUrl(url) {
  if (!url) return null;
  const existing = MEDIA_BLOBS.get(url);
  if (existing) return existing;
  const res = await fetch(url, { headers: { "Authorization": authHeader() } });
  if (!res.ok) throw new Error(`media fetch failed (${res.status})`);
  const blob = await res.blob();
  const objUrl = URL.createObjectURL(blob);
  MEDIA_BLOBS.set(url, objUrl);
  return objUrl;
}
function promptForKey() {
  const v = window.prompt("API key (leave empty for local mode):", "");
  if (v) sessionStorage.setItem("cw_key", v);
  else sessionStorage.removeItem("cw_key");
  updateBadge();
}
function showAuthError() {
  const el = $("#uploadError");
  el.textContent = "Unauthorized — enter your API key.";
  el.style.display = "block";
  const btn = $("#startBtn");
  btn.disabled = false;
  promptForKey();
}

/* ---------- badges ---------- */
function updateBadge() {
  const badge = $("#apiKeyBadge");
  const key = sessionStorage.getItem("cw_key");
  badge.textContent = key ? "API key: set" : "API key: none";
  badge.className = key ? "badge badge-ok" : "badge badge-warn";
  badge.title = key ? "API key configured (sessionStorage)" : "Add an API key";
  badge.style.cursor = "pointer";
  badge.onclick = () => promptForKey();
}
updateBadge();

/* ---------- dropzone ---------- */
const dropzone = $("#dropzone");
const fileInput = $("#fileInput");
const dropName = $("#dropFileName");
const startBtn = $("#startBtn");
const uploadError = $("#uploadError");
let selectedFile = null;

fileInput.addEventListener("change", () => { selectedFile = fileInput.files[0] || null; refreshDrop(selectedFile); });
["dragenter", "dragover"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); }));
dropzone.addEventListener("drop", (e) => {
  const files = e.dataTransfer?.files;
  if (files && files.length) {
    selectedFile = files[0];
    fileInput.files = files;
    refreshDrop(selectedFile);
  }
});
function refreshDrop(file) {
  if (file) {
    dropName.textContent = `${file.name} · ${(file.size / (1024 * 1024)).toFixed(1)} MB`;
    startBtn.disabled = false;
  } else {
    dropName.textContent = "";
    startBtn.disabled = true;
  }
  uploadError.textContent = "";
}

/* ---------- upload ---------- */
startBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  uploadError.textContent = "";
  startBtn.disabled = true;
  startBtn.textContent = "Uploading…";
  try {
    const res = await api.upload(selectedFile);
    state.jobId = res.job_id;
    history.replaceState({}, "", `?job_id=${state.jobId}`);
    showSection("discoverySection");
    resetOutput();
    renderJobShell();
    startPolling();
  } catch (e) {
    uploadError.textContent = String(e.message || e);
    startBtn.disabled = false;
    startBtn.textContent = "Start discovery";
  }
});

/* ---------- rendering ---------- */
function showSection(id) {
  $$("section.card").forEach((s) => (s.hidden = true));
  $(`#${id}`).hidden = false;
  if (id !== "outputSection") $("#outputSection").hidden = true;
  window.scrollTo({ top: 0, behavior: "smooth" });
}
function resetOutput() {
  $("#outputSection").hidden = true;
  $("#preview").removeAttribute("src");
  $("#downloadLink").removeAttribute("href");
}
function setChip(el, status) {
  el.textContent = status || "—";
  el.dataset.status = status || "";
}
function setProgress(percent, note) {
  $("#progressBar").style.width = `${percent || 0}%`;
  $("#jobProgress").textContent = note || "";
}
function showSectionsFor(status) {
  // Hide selection form until discovered
  const form = $("#selectForm");
  form.style.display = ["discovered"].includes(status) ? "grid" : "none";
  $("#outputSection").hidden = status !== "completed";
  if (status === "completed") showOutput();
}

function renderEntities(entities, unmatched) {
  $("#entitiesTitle").textContent = `Detected identities · ${entities.length}`;
  const grid = $("#entitiesGrid");
  grid.innerHTML = "";
  if (!entities.length) {
    grid.innerHTML = `<p class="hint">No clustered identities found yet.</p>`;
  }
  entities.forEach((e) => {
    const card = document.createElement("div");
    card.className = "entity-card" + (state.blurChecked.has(e.identity_id) ? " selected" : "") + (e.flagged ? " flagged" : "");
    card.dataset.iid = e.identity_id;
    const thumbsHtml = (e.thumb_urls && e.thumb_urls.length)
      ? e.thumb_urls.map((t) => `<img class="thumb-img" data-thumb-url="${escapeHtml(t.url)}" alt="face thumb" loading="lazy" />`).join("")
      : `<div class="thumb-empty">No thumbnail</div>`;
    const tcount = (e.tracklets || []).length;
    const ts = (e.timestamps || []).map(([s, t]) => `${fmtTime(s)}–${fmtTime(t)}`).join(" · ");
    const lowConf = e.avg_confidence < 0.45;
    card.innerHTML = `
      <div class="entity-thumbs">${thumbsHtml}</div>
      <div class="entity-meta">
        <strong>${escapeHtml(e.identity_id)}</strong>
        <span>${e.detection_count} detections · ${e.total_duration_sec.toFixed(1)}s · ${tcount} tracklet${tcount === 1 ? "" : "s"}</span>
        <span class="timestamps">${escapeHtml(ts)}</span>
      </div>
      <div class="entity-conf">
        <div class="confbar"><div class="confbar-fill ${lowConf ? "low" : ""}" style="width:${(100 * e.avg_confidence).toFixed(0)}%"></div></div>
        <span>${(e.avg_confidence * 100).toFixed(0)}%</span>
      </div>
      <div class="entity-actions">
        <label class="checkbox small"><input type="checkbox" class="blur-check" ${state.blurChecked.has(e.identity_id) ? "checked" : ""} /> Blur</label>
        <button class="merge" data-act="merge">Merge…</button>
        <button class="flag" data-act="flag">${e.flagged ? "Unflag" : "Flag"}</button>
      </div>`;

    card.querySelector(".blur-check").addEventListener("change", (ev) => {
      if (ev.target.checked) state.blurChecked.add(e.identity_id);
      else state.blurChecked.delete(e.identity_id);
      card.classList.toggle("selected", ev.target.checked);
    });
    card.querySelector('[data-act="merge"]').addEventListener("click", () => handleMergeClick(e.identity_id));
    card.querySelector('[data-act="flag"]').addEventListener("click", () => toggleFlag(e.identity_id));
    // authenticated thumbnails: fetch as blob, hand the element an object URL
    card.querySelectorAll("img.thumb-img").forEach((img) => {
      const url = img.getAttribute("data-thumb-url");
      if (!url) return;
      // if no key configured, skip the blob dance — direct URL works
      if (!sessionStorage.getItem("cw_key")) { img.src = url; return; }
      fetchMediaBlobUrl(url).then((objUrl) => { if (objUrl) img.src = objUrl; })
        .catch(() => { img.style.visibility = "hidden"; });
    });
    grid.appendChild(card);
  });

  // unmatched section
  const unmatchedBox = $("#unmatchedBox");
  const unmatchedList = $("#unmatchedList");
  if (unmatched && unmatched.length) {
    unmatchedBox.hidden = false;
    unmatchedList.innerHTML = unmatched.slice(0, 20).map((u) =>
      `<li><strong>${escapeHtml(u.tracklet_id || "tracklet")}</strong> · conf ${(u.avg_confidence * 100).toFixed(0)}% · ${u.detection_count || 0} detections</li>`
    ).join("");
  } else {
    unmatchedBox.hidden = true;
    unmatchedList.innerHTML = "";
  }
}

function fmtTime(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* ---------- merge controls ---------- */
function handleMergeClick(iid) {
  const btn = null; // visual indicator via state
  if (!state.mergingWithId) {
    state.mergingWithId = iid;
    $$(".entity-card button.merge").forEach((b) => b.style.opacity = "1");
    alert(`Now click "Merge…" on another cluster card to merge with ${iid}.\n\n(Click the same cluster again to cancel.)`);
    return;
  }
  if (state.mergingWithId === iid) { state.mergingWithId = null; alert("Merge cancelled."); return; }
  const a = state.mergingWithId, b = iid;
  state.mergingWithId = null;
  confirmMerge(a, b);
}
async function confirmMerge(a, b) {
  if (!confirm(`Merge cluster ${b} into ${a} (keeping ${a})?\n\nThe combined cluster will be merged — this is destructive and cannot be undone.`)) return;
  try {
    await api.json(`/api/jobs/${state.jobId}/merge`, { method: "POST", body: JSON.stringify({ ids: [a, b] }) });
    await refreshJob();
  } catch (e) {
    alert(`Merge failed: ${e.message || e}`);
  }
}

async function toggleFlag(iid) {
  const e = (state.data?.entities || []).find((x) => x.identity_id === iid);
  const flagged = !(e && e.flagged);
  try {
    await api.json(`/api/jobs/${state.jobId}/flag`, { method: "POST", body: JSON.stringify({ identity_id: iid, flag: flagged }) });
    await refreshJob();
  } catch (e2) { alert(`Flag failed: ${e2.message || e2}`); }
}

/* ---------- polling / refresh ---------- */
async function refreshJob() {
  const id = state.jobId;
  if (!id) return;
  let data;
  try { data = await api.json(`/api/jobs/${id}`); }
  catch (e) { return; }
  state.data = data;
  const status = data.status;
  const chip = $("#jobStatusChip");
  setChip(chip, status);
  setProgress(data.progress?.percent ?? (status === "completed" ? 100 : 0), data.progress?.note || "");

  if (status === "no_faces") {
    $("#noFacesWarning").hidden = false;
    $("#entitiesGrid").innerHTML = `<p class="hint">No faces detected.</p>`;
    $("#unmatchedBox").hidden = true;
    $("#selectForm").style.display = "none";
  } else {
    $("#noFacesWarning").hidden = true;
  }

  if (status === "discovered") {
    renderEntities(data.entities || [], data.unmatched || []);
    populateKeepOneDropdown(data.entities || []);
    $("#selectForm").style.display = "grid";
  } else if (status === "encoding") {
    $("#selectForm").style.display = "none";
  } else if (status === "completed") {
    showOutput(data);
  } else if (status === "failed") {
    $("#discoveryError").textContent = data.failure_reason ? `Phase 1/2 failed: ${data.failure_reason}` : "Phase failed";
  }
  showSectionsFor(status);
}
function startPolling() {
  stopPolling();
  refreshJob();
  state.pollTimer = setInterval(refreshJob, 2500);
}
function stopPolling() {
  if (state.pollTimer) { clearInterval(state.pollTimer); state.pollTimer = null; }
}

function populateKeepOneDropdown(entities) {
  const sel = $("#keepOneSelect");
  sel.innerHTML =
    `<option value="">— keep this identity unblurred —</option>` +
    entities.map((e) => `<option value="${escapeHtml(e.identity_id)}">${escapeHtml(e.identity_id)} (conf ${(e.avg_confidence * 100).toFixed(0)}%)</option>`).join("");
}

/* ---------- selection submit ---------- */
$$("input[name=mode]").forEach((r) =>
  r.addEventListener("change", () => {
    const mode = document.querySelector("input[name=mode]:checked").value;
    $("#selectedModeTools").style.display = mode === "selected" ? "block" : "none";
    $("#keepOneTools").style.display = mode === "keep_one" ? "block" : "none";
    $$(".blur-check").forEach((c) => (c.disabled = mode === "keep_one"));
    $$(".entity-card").forEach((c) => c.classList.toggle("selected", mode === "selected" && c.querySelector(".blur-check")?.checked));
  })
);

$("#selectForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const mode = document.querySelector("input[name=mode]:checked").value;
  const style = $("#blurStyle").value;
  const strict = $("#strictToggle").checked;
  const blurIds = mode === "selected" ? Array.from(state.blurChecked) : [];
  const keepOneId = mode === "keep_one" ? $("#keepOneSelect").value : null;
  const err = $("#selectionError"); err.textContent = "";
  if (mode === "selected" && blurIds.length === 0) {
    err.textContent = "Select at least one identity to blur.";
    return;
  }
  if (mode === "keep_one" && !keepOneId) {
    err.textContent = "Choose the identity to keep.";
    return;
  }
  const btn = $("#submitSelect");
  btn.disabled = true; btn.textContent = "Submitting…";
  try {
    const res = await api.json(`/api/jobs/${state.jobId}/select`, {
      method: "POST",
      body: JSON.stringify({ mode, blur_ids: blurIds, keep_one_id: keepOneId, blur_style: style, strict }),
    });
    // keep polling; show output section when completed
    startPolling();
  } catch (e) {
    err.textContent = String(e.message || e);
    btn.disabled = false; btn.textContent = "Blur & export";
  }
});

/* ---------- output ---------- */
function showOutput(data) {
  data = data || state.data;
  if (!data) return;
  $("#outputSection").hidden = false;
  const chip = $("#outputStatusChip");
  setChip(chip, "completed");
  $("#outputProgress").textContent = data.output?.frames_written ? `${data.output.frames_written} frames · elapsed ${(data.output.elapsed_sec || 0).toFixed(1)}s` : "";
  const preview = $("#preview");
  const url = `/api/jobs/${state.jobId}/output?preview=1`;
  const dl = $("#downloadLink");
  const href = `/api/jobs/${state.jobId}/output`;
  if (!sessionStorage.getItem("cw_key")) {
    // no key: plain relative URLs work directly
    if (preview.src !== new URL(url, location.origin).href) preview.src = url;
    dl.href = href;
  } else {
    // authenticated: fetch as blob and stream from object URL
    fetchMediaBlobUrl(url).then((objUrl) => { if (objUrl) preview.src = objUrl; })
      .catch(() => { preview.removeAttribute("src"); });
    fetchMediaBlobUrl(href).then((objUrl) => { if (objUrl) dl.href = objUrl; })
      .catch(() => { dl.removeAttribute("href"); });
  }
  dl.innerHTML = "Download MP4";
  $("#resultsJson").textContent = JSON.stringify({ probe: data.probe, output: data.output, selection: data.selection }, null, 2);
  stopPolling();
}

/* ---------- cleanup ---------- */
$("#deleteBtn").addEventListener("click", async () => {
  if (!confirm("Delete this job and all of its data (upload, thumbnails, output)? This cannot be undone.")) return;
  try {
    await api.json(`/api/jobs/${state.jobId}/cleanup`, { method: "POST" });
    resetOutput();
    history.replaceState({}, "", location.pathname);
    state.jobId = null;
    showSection("uploadSection");
    startBtn.disabled = false; startBtn.textContent = "Start discovery";
  } catch (e) { alert(`Delete failed: ${e.message || e}`); }
});

/* ---------- resume / init ---------- */
async function init() {
  if (state.jobId) {
    showSection("discoverySection");
    resetOutput();
    startPolling();
  } else {
    showSection("uploadSection");
  }
}
window.addEventListener("DOMContentLoaded", init);
