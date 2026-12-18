(() => {
  const authRequired = document.body.dataset.authRequired === "1";
  const STORAGE_KEY = "hk_video_access_key";

  let activeMode = "text";
  let activeJobId = null;
  let jobTimer = null;

  const els = {
    accessKeyInput: document.getElementById("accessKeyInput"),
    saveKeyBtn: document.getElementById("saveKeyBtn"),
    loadModelBtn: document.getElementById("loadModelBtn"),
    unloadModelBtn: document.getElementById("unloadModelBtn"),
    modelStateBadge: document.getElementById("modelStateBadge"),
    dtypeInfo: document.getElementById("dtypeInfo"),
    cacheBadge: document.getElementById("cacheBadge"),
    hfHomeText: document.getElementById("hfHomeText"),
    gpuNameText: document.getElementById("gpuNameText"),
    vramText: document.getElementById("vramText"),
    ramText: document.getElementById("ramText"),
    diskText: document.getElementById("diskText"),
    errorBanner: document.getElementById("errorBanner"),
    modeTabs: document.querySelectorAll(".mode-tab"),
    imageUploadGroup: document.getElementById("imageUploadGroup"),
    imageFile: document.getElementById("imageFile"),
    imagePreviewWrap: document.getElementById("imagePreviewWrap"),
    imagePreview: document.getElementById("imagePreview"),
    generateForm: document.getElementById("generateForm"),
    promptInput: document.getElementById("promptInput"),
    negativePromptInput: document.getElementById("negativePromptInput"),
    widthInput: document.getElementById("widthInput"),
    heightInput: document.getElementById("heightInput"),
    framesInput: document.getElementById("framesInput"),
    fpsInput: document.getElementById("fpsInput"),
    stepsInput: document.getElementById("stepsInput"),
    guidanceInput: document.getElementById("guidanceInput"),
    seedInput: document.getElementById("seedInput"),
    durationHint: document.getElementById("durationHint"),
    limitsText: document.getElementById("limitsText"),
    generateBtn: document.getElementById("generateBtn"),
    cancelBtn: document.getElementById("cancelBtn"),
    progressBox: document.getElementById("progressBox"),
    progressStatus: document.getElementById("progressStatus"),
    progressTiming: document.getElementById("progressTiming"),
    progressBar: document.getElementById("progressBar"),
    progressDetail: document.getElementById("progressDetail"),
    playerPlaceholder: document.getElementById("playerPlaceholder"),
    playerWrap: document.getElementById("playerWrap"),
    videoPlayer: document.getElementById("videoPlayer"),
    videoMetaText: document.getElementById("videoMetaText"),
    downloadBtn: document.getElementById("downloadBtn"),
    recentList: document.getElementById("recentList"),
  };

  function getAccessKey() {
    return (localStorage.getItem(STORAGE_KEY) || "").trim();
  }

  function withKeyUrl(url) {
    const key = getAccessKey();
    if (!authRequired || !key) return url;
    const sep = url.includes("?") ? "&" : "?";
    return `${url}${sep}key=${encodeURIComponent(key)}`;
  }

  async function apiFetch(url, options = {}) {
    const headers = new Headers(options.headers || {});
    const key = getAccessKey();
    if (key) headers.set("X-Access-Key", key);
    const resp = await fetch(url, { ...options, headers });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || `Request failed (${resp.status})`);
    }
    return data;
  }

  function showError(msg) {
    if (!msg) {
      els.errorBanner.textContent = "";
      els.errorBanner.classList.add("hidden");
      return;
    }
    els.errorBanner.textContent = msg;
    els.errorBanner.classList.remove("hidden");
  }

  function updateDurationHint() {
    const frames = Number(els.framesInput.value) || 0;
    const fps = Number(els.fpsInput.value) || 24;
    const sec = frames > 0 && fps > 0 ? (frames / fps).toFixed(2) : "0.00";
    els.durationHint.textContent = `(~${sec}s)`;
  }

  function playVideoItem(item) {
    if (!item || !item.video_url) return;
    const src = withKeyUrl(item.video_url);
    els.playerPlaceholder.classList.add("hidden");
    els.playerWrap.classList.remove("hidden");
    els.videoPlayer.src = src;
    els.downloadBtn.href = src;
    els.downloadBtn.setAttribute("download", item.filename || "video.mp4");
    els.videoMetaText.textContent =
      `${item.width}x${item.height} · ${item.num_frames}f @ ${item.fps}fps · ` +
      `${item.elapsed_seconds ?? "?"}s · seed ${item.seed}`;
  }

  function renderRecentVideos(items) {
    els.recentList.innerHTML = "";
    if (!items || items.length === 0) {
      const li = document.createElement("li");
      li.className = "recent-item-sub";
      li.textContent = "No generated videos yet.";
      els.recentList.appendChild(li);
      return;
    }
    for (const item of items) {
      const li = document.createElement("li");
      li.className = "recent-item";
      const left = document.createElement("div");
      const title = document.createElement("div");
      title.className = "recent-item-title";
      title.textContent = (item.prompt || item.filename || "Video").slice(0, 72);
      const sub = document.createElement("div");
      sub.className = "recent-item-sub";
      sub.textContent = `${item.mode || "text"} · ${item.width}x${item.height} · ${item.num_frames}f @ ${item.fps}fps`;
      left.appendChild(title);
      left.appendChild(sub);

      const dl = document.createElement("a");
      dl.className = "btn btn-secondary";
      dl.textContent = "MP4";
      dl.href = withKeyUrl(item.video_url);
      dl.setAttribute("download", item.filename || "video.mp4");
      dl.addEventListener("click", (e) => e.stopPropagation());

      li.appendChild(left);
      li.appendChild(dl);
      li.addEventListener("click", () => playVideoItem(item));
      els.recentList.appendChild(li);
    }
  }

  async function refreshStatus() {
    try {
      const st = await apiFetch("/api/status");
      showError(st.last_error || "");

      els.modelStateBadge.textContent = st.status;
      els.modelStateBadge.className = `badge ${
        st.loaded ? "badge-ok" : st.status === "error" ? "badge-err" : "badge-warn"
      }`;
      els.dtypeInfo.textContent = st.loaded
        ? `dtype: ${st.dtype} / vae: ${st.vae_dtype} · load ${st.load_time_seconds ?? "?"}s`
        : "Not loaded yet (lazy)";

      const cached = Boolean(st.cache && st.cache.cached);
      els.cacheBadge.textContent = cached ? "cached" : "not cached";
      els.cacheBadge.className = `badge ${cached ? "badge-ok" : "badge-warn"}`;
      els.hfHomeText.textContent = st.hf_home || "";

      const m = st.memory || {};
      els.gpuNameText.textContent = m.cuda_available ? `${m.gpu_name} (GPU ${st.cuda_visible_devices})` : "No CUDA GPU";
      els.vramText.textContent = m.cuda_available
        ? `Free ${m.vram_free_gb} / ${m.vram_total_gb} GB (alloc ${m.vram_allocated_gb} GB)`
        : "CPU only";
      els.ramText.textContent = `RAM ${m.ram_avail_gb} / ${m.ram_total_gb} GB free`;
      els.diskText.textContent = `Out disk ${m.disk_free_gb} GB · Cache disk ${m.cache_disk_free_gb} GB`;

      if (st.limits) {
        els.widthInput.max = String(st.limits.max_width);
        els.heightInput.max = String(st.limits.max_height);
        els.framesInput.max = String(st.limits.max_frames);
        els.limitsText.textContent = `Max ${st.limits.max_width}x${st.limits.max_height} · ${st.limits.max_frames} frames`;
      }

      els.loadModelBtn.disabled = st.loaded || st.status === "loading";
      els.unloadModelBtn.disabled = !st.loaded;
      renderRecentVideos(st.recent_videos || []);

      if (st.active_job && !activeJobId) {
        startPolling(st.active_job.job_id);
      }
    } catch (err) {
      showError(err.message);
    }
  }

  function startPolling(jobId) {
    activeJobId = jobId;
    els.progressBox.classList.remove("hidden");
    els.cancelBtn.classList.remove("hidden");
    els.generateBtn.disabled = true;

    if (jobTimer) clearInterval(jobTimer);
    const poll = async () => {
      try {
        const job = await apiFetch(`/api/jobs/${jobId}`);
        els.progressStatus.textContent = `Status: ${job.status}`;
        els.progressTiming.textContent = `${job.elapsed_seconds}s`;
        els.progressBar.style.width = `${job.progress_pct}%`;
        els.progressDetail.textContent = `Step ${job.step} / ${job.total_steps}` +
          (job.peak_vram_mb ? ` · Peak VRAM ${job.peak_vram_mb} MB` : "");

        if (["completed", "failed", "cancelled"].includes(job.status)) {
          clearInterval(jobTimer);
          jobTimer = null;
          activeJobId = null;
          els.cancelBtn.classList.add("hidden");
          els.generateBtn.disabled = false;

          if (job.status === "completed" && job.result) {
            showError("");
            playVideoItem(job.result);
          } else if (job.error) {
            showError(job.error);
          }
          refreshStatus();
        }
      } catch (err) {
        clearInterval(jobTimer);
        jobTimer = null;
        activeJobId = null;
        els.cancelBtn.classList.add("hidden");
        els.generateBtn.disabled = false;
        showError(err.message);
      }
    };
    poll();
    jobTimer = setInterval(poll, 1000);
  }

  els.modeTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      activeMode = btn.dataset.mode;
      els.modeTabs.forEach((t) => t.classList.toggle("active", t === btn));
      els.imageUploadGroup.classList.toggle("hidden", activeMode !== "image");
    });
  });

  els.imageFile.addEventListener("change", () => {
    const file = els.imageFile.files && els.imageFile.files[0];
    if (!file) {
      els.imagePreviewWrap.classList.add("hidden");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      els.imagePreview.src = reader.result;
      els.imagePreviewWrap.classList.remove("hidden");
    };
    reader.readAsDataURL(file);
  });

  if (els.saveKeyBtn && els.accessKeyInput) {
    els.accessKeyInput.value = getAccessKey();
    els.saveKeyBtn.addEventListener("click", () => {
      localStorage.setItem(STORAGE_KEY, els.accessKeyInput.value.trim());
      refreshStatus();
    });
  }

  els.loadModelBtn.addEventListener("click", async () => {
    showError("");
    els.loadModelBtn.disabled = true;
    els.modelStateBadge.textContent = "loading...";
    try {
      await apiFetch("/api/model/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_calibration: true }),
      });
      await refreshStatus();
    } catch (err) {
      showError(err.message);
      await refreshStatus();
    }
  });

  els.unloadModelBtn.addEventListener("click", async () => {
    showError("");
    try {
      await apiFetch("/api/model/unload", { method: "POST" });
      await refreshStatus();
    } catch (err) {
      showError(err.message);
    }
  });

  els.cancelBtn.addEventListener("click", async () => {
    if (!activeJobId) return;
    try {
      await apiFetch(`/api/jobs/${activeJobId}/cancel`, { method: "POST" });
    } catch (err) {
      showError(err.message);
    }
  });

  els.generateForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    showError("");
    try {
      let job;
      if (activeMode === "text") {
        job = await apiFetch("/api/generate/text", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt: els.promptInput.value,
            negative_prompt: els.negativePromptInput.value,
            width: Number(els.widthInput.value),
            height: Number(els.heightInput.value),
            num_frames: Number(els.framesInput.value),
            fps: Number(els.fpsInput.value),
            steps: Number(els.stepsInput.value),
            guidance_scale: Number(els.guidanceInput.value),
            seed: Number(els.seedInput.value),
          }),
        });
      } else {
        const file = els.imageFile.files && els.imageFile.files[0];
        if (!file) throw new Error("Please select an image for Image-to-Video.");
        const formData = new FormData();
        formData.append("image", file);
        formData.append("prompt", els.promptInput.value);
        formData.append("negative_prompt", els.negativePromptInput.value);
        formData.append("width", els.widthInput.value);
        formData.append("height", els.heightInput.value);
        formData.append("num_frames", els.framesInput.value);
        formData.append("fps", els.fpsInput.value);
        formData.append("steps", els.stepsInput.value);
        formData.append("guidance_scale", els.guidanceInput.value);
        formData.append("seed", els.seedInput.value);
        job = await apiFetch("/api/generate/image", {
          method: "POST",
          body: formData,
        });
      }
      startPolling(job.job_id);
    } catch (err) {
      showError(err.message);
    }
  });

  els.framesInput.addEventListener("input", updateDurationHint);
  els.fpsInput.addEventListener("input", updateDurationHint);

  updateDurationHint();
  refreshStatus();
})();
