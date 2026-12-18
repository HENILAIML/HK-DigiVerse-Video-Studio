(() => {
  const authRequired = document.body.dataset.authRequired === "1";
  const ACCESS_STORAGE_KEY = "hk_video_access_key";
  const THEME_STORAGE_KEY = "hk_video_theme";

  let activeMode = "text";
  let activeJobId = null;
  let jobTimer = null;
  let cachedVideos = [];
  let galleryFilter = "all";

  const els = {
    workspaceShell: document.getElementById("workspaceShell"),
    sidebarBackdrop: document.getElementById("sidebarBackdrop"),
    sidebarOpen: document.getElementById("sidebarOpen"),
    sidebarClose: document.getElementById("sidebarClose"),
    sidebarToggleBtn: document.getElementById("sidebarToggleBtn"),
    navCreate: document.getElementById("navCreate"),
    navGallery: document.getElementById("navGallery"),
    pageCreate: document.getElementById("pageCreate"),
    pageGallery: document.getElementById("pageGallery"),
    pageHeading: document.getElementById("pageHeading"),
    themeToggleBtn: document.getElementById("themeToggleBtn"),
    themeLabel: document.getElementById("themeLabel"),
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
    limitsText: document.getElementById("limitsText"),
    errorBanner: document.getElementById("errorBanner"),
    emptyStage: document.getElementById("emptyStage"),
    playerWrap: document.getElementById("playerWrap"),
    playerModePill: document.getElementById("playerModePill"),
    playerPromptText: document.getElementById("playerPromptText"),
    videoPlayer: document.getElementById("videoPlayer"),
    videoMetaText: document.getElementById("videoMetaText"),
    downloadBtn: document.getElementById("downloadBtn"),
    progressBox: document.getElementById("progressBox"),
    progressStatus: document.getElementById("progressStatus"),
    progressTiming: document.getElementById("progressTiming"),
    progressBar: document.getElementById("progressBar"),
    progressDetail: document.getElementById("progressDetail"),
    cancelBtn: document.getElementById("cancelBtn"),
    modeTabs: document.querySelectorAll(".mode-tab"),
    toggleSettingsBtn: document.getElementById("toggleSettingsBtn"),
    settingsSummaryText: document.getElementById("settingsSummaryText"),
    paramsDrawer: document.getElementById("paramsDrawer"),
    imageFile: document.getElementById("imageFile"),
    attachBtn: document.getElementById("attachBtn"),
    imagePreviewWrap: document.getElementById("imagePreviewWrap"),
    imagePreview: document.getElementById("imagePreview"),
    refFileName: document.getElementById("refFileName"),
    clearImageBtn: document.getElementById("clearImageBtn"),
    generateForm: document.getElementById("generateForm"),
    promptInput: document.getElementById("promptInput"),
    clearPromptBtn: document.getElementById("clearPromptBtn"),
    negativePromptInput: document.getElementById("negativePromptInput"),
    widthInput: document.getElementById("widthInput"),
    heightInput: document.getElementById("heightInput"),
    framesInput: document.getElementById("framesInput"),
    fpsInput: document.getElementById("fpsInput"),
    stepsInput: document.getElementById("stepsInput"),
    guidanceInput: document.getElementById("guidanceInput"),
    seedInput: document.getElementById("seedInput"),
    durationHint: document.getElementById("durationHint"),
    generateBtn: document.getElementById("generateBtn"),
    recentList: document.getElementById("recentList"),
    recentCount: document.getElementById("recentCount"),
    galleryBadge: document.getElementById("galleryBadge"),
    gallerySearch: document.getElementById("gallerySearch"),
    galleryFilters: document.querySelectorAll(".filter-pill"),
    galleryCount: document.getElementById("galleryCount"),
    galleryEmpty: document.getElementById("galleryEmpty"),
    galleryGrid: document.getElementById("galleryGrid"),
  };

  function applyTheme(theme) {
    const chosen = theme === "white" ? "white" : "black";
    document.documentElement.setAttribute("data-theme", chosen);
    localStorage.setItem(THEME_STORAGE_KEY, chosen);
    els.themeLabel.textContent = chosen === "black" ? "White theme" : "Black theme";
  }

  function getAccessKey() {
    return (localStorage.getItem(ACCESS_STORAGE_KEY) || "").trim();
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

  function setMode(mode) {
    activeMode = mode === "image" ? "image" : "text";
    els.modeTabs.forEach((btn) => btn.classList.toggle("active", btn.dataset.mode === activeMode));
  }

  function setRoute(route) {
    const isGallery = route === "gallery";
    els.navCreate.classList.toggle("active", !isGallery);
    els.navGallery.classList.toggle("active", isGallery);
    els.pageCreate.classList.toggle("hidden", isGallery);
    els.pageGallery.classList.toggle("hidden", !isGallery);
    els.pageHeading.textContent = isGallery ? "Video Gallery" : "Video Studio";
    els.workspaceShell.classList.remove("mobile-sidebar-open");
    els.sidebarBackdrop.hidden = true;
    if (isGallery) renderGallery();
  }

  function updateSettingsSummary() {
    const w = Number(els.widthInput.value) || 704;
    const h = Number(els.heightInput.value) || 480;
    const frames = Number(els.framesInput.value) || 49;
    const fps = Number(els.fpsInput.value) || 24;
    const steps = Number(els.stepsInput.value) || 30;
    const cfg = Number(els.guidanceInput.value) || 3.0;
    const sec = frames > 0 && fps > 0 ? (frames / fps).toFixed(2) : "0.00";
    els.durationHint.textContent = `(~${sec}s)`;
    els.settingsSummaryText.textContent = `${w}×${h} · ${frames}f (~${sec}s) · ${fps}fps · ${steps} steps · CFG ${cfg}`;
  }

  function playVideoItem(item) {
    if (!item || !item.video_url) return;
    setRoute("create");
    const src = withKeyUrl(item.video_url);
    els.emptyStage.classList.add("hidden");
    els.playerWrap.classList.remove("hidden");
    els.playerModePill.textContent = item.mode === "image" ? "image-to-video" : "text-to-video";
    els.playerPromptText.textContent = item.prompt || item.filename || "";
    els.videoPlayer.src = src;
    els.downloadBtn.href = src;
    els.downloadBtn.setAttribute("download", item.filename || "video.mp4");
    const vramPart = item.peak_vram_mb ? ` · peak ${item.peak_vram_mb} MB` : "";
    els.videoMetaText.textContent =
      `${item.width}×${item.height} · ${item.num_frames} frames @ ${item.fps} fps · ` +
      `time ${item.elapsed_seconds ?? "?"}s · seed ${item.seed}${vramPart}`;
  }

  function renderRecentVideos(items) {
    els.recentList.innerHTML = "";
    els.recentCount.textContent = String(items.length);
    els.galleryBadge.textContent = String(items.length);

    if (!items.length) {
      const li = document.createElement("li");
      li.className = "recent-item-sub";
      li.textContent = "No generated videos yet.";
      els.recentList.appendChild(li);
      return;
    }

    for (const item of items) {
      const li = document.createElement("li");
      li.className = "recent-item";
      const wrap = document.createElement("div");
      const title = document.createElement("div");
      title.className = "recent-item-title";
      title.textContent = (item.prompt || item.filename || "Video").slice(0, 48);
      const sub = document.createElement("div");
      sub.className = "recent-item-sub";
      sub.textContent = `${item.mode || "text"} · ${item.width}×${item.height} · ${item.num_frames}f`;
      wrap.appendChild(title);
      wrap.appendChild(sub);
      li.appendChild(wrap);
      li.addEventListener("click", () => playVideoItem(item));
      els.recentList.appendChild(li);
    }
  }

  function renderGallery() {
    const query = (els.gallerySearch.value || "").trim().toLowerCase();
    const filtered = cachedVideos.filter((v) => {
      if (galleryFilter !== "all" && (v.mode || "text") !== galleryFilter) return false;
      if (query && !(v.prompt || "").toLowerCase().includes(query)) return false;
      return true;
    });
    els.galleryCount.textContent = `${filtered.length} item${filtered.length === 1 ? "" : "s"}`;
    els.galleryGrid.innerHTML = "";
    els.galleryEmpty.classList.toggle("hidden", filtered.length > 0);

    for (const item of filtered) {
      const card = document.createElement("article");
      card.className = "gallery-card";

      const vid = document.createElement("video");
      vid.controls = true;
      vid.preload = "metadata";
      vid.src = withKeyUrl(item.video_url);

      const body = document.createElement("div");
      body.className = "gallery-card-body";

      const promptEl = document.createElement("p");
      promptEl.className = "gallery-card-prompt";
      promptEl.textContent = item.prompt || item.filename || "Generated Video";

      const metaEl = document.createElement("div");
      metaEl.className = "gallery-card-meta";
      metaEl.textContent = `${item.mode || "text"} · ${item.width}×${item.height} · ${item.num_frames}f @ ${item.fps}fps · ${item.elapsed_seconds ?? "?"}s`;

      const actions = document.createElement("div");
      actions.className = "gallery-card-actions";

      const openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.className = "btn btn-outline btn-sm";
      openBtn.textContent = "Open";
      openBtn.addEventListener("click", () => playVideoItem(item));

      const dl = document.createElement("a");
      dl.className = "btn btn-primary btn-sm";
      dl.textContent = "Download MP4";
      dl.href = withKeyUrl(item.video_url);
      dl.setAttribute("download", item.filename || "video.mp4");

      actions.appendChild(openBtn);
      actions.appendChild(dl);
      body.appendChild(promptEl);
      body.appendChild(metaEl);
      body.appendChild(actions);
      card.appendChild(vid);
      card.appendChild(body);
      els.galleryGrid.appendChild(card);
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
        ? `dtype ${st.dtype} / vae ${st.vae_dtype} (${st.load_time_seconds ?? "?"}s)`
        : "Not loaded yet (lazy)";

      const cached = Boolean(st.cache && st.cache.cached);
      els.cacheBadge.textContent = cached ? "cached" : "not cached";
      els.cacheBadge.className = `badge ${cached ? "badge-ok" : "badge-warn"}`;
      els.hfHomeText.textContent = st.hf_home ? `Cache: ${st.hf_home}` : "";

      const m = st.memory || {};
      els.gpuNameText.textContent = m.cuda_available
        ? `GPU ${st.cuda_visible_devices}: ${m.gpu_name}`
        : "GPU: None (CPU only)";
      els.vramText.textContent = m.cuda_available
        ? `VRAM: ${m.vram_free_gb} / ${m.vram_total_gb} GB free (alloc ${m.vram_allocated_gb} GB)`
        : "VRAM: 0 GB";
      els.ramText.textContent = `RAM: ${m.ram_avail_gb} / ${m.ram_total_gb} GB free`;
      els.diskText.textContent = `Disk: ${m.disk_free_gb} GB out · ${m.cache_disk_free_gb} GB cache`;

      if (st.limits) {
        els.widthInput.max = String(st.limits.max_width);
        els.heightInput.max = String(st.limits.max_height);
        els.framesInput.max = String(st.limits.max_frames);
        els.limitsText.textContent = `Max ${st.limits.max_width}×${st.limits.max_height} · ${st.limits.max_frames}f`;
      }

      els.loadModelBtn.disabled = st.loaded || st.status === "loading";
      els.unloadModelBtn.disabled = !st.loaded;

      cachedVideos = st.recent_videos || [];
      renderRecentVideos(cachedVideos);
      if (!els.pageGallery.classList.contains("hidden")) renderGallery();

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
        els.progressDetail.textContent =
          `Step ${job.step} / ${job.total_steps}` +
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

  // Event wiring
  els.themeToggleBtn.addEventListener("click", () => {
    const curr = document.documentElement.getAttribute("data-theme");
    applyTheme(curr === "black" ? "white" : "black");
  });

  els.sidebarToggleBtn.addEventListener("click", () => {
    const collapsed = els.workspaceShell.classList.toggle("sidebar-collapsed");
    els.sidebarToggleBtn.setAttribute("aria-expanded", String(!collapsed));
  });

  els.sidebarOpen.addEventListener("click", () => {
    els.workspaceShell.classList.add("mobile-sidebar-open");
    els.sidebarBackdrop.hidden = false;
  });

  const closeMobileSidebar = () => {
    els.workspaceShell.classList.remove("mobile-sidebar-open");
    els.sidebarBackdrop.hidden = true;
  };
  els.sidebarClose.addEventListener("click", closeMobileSidebar);
  els.sidebarBackdrop.addEventListener("click", closeMobileSidebar);

  els.navCreate.addEventListener("click", () => setRoute("create"));
  els.navGallery.addEventListener("click", () => setRoute("gallery"));

  els.modeTabs.forEach((btn) => btn.addEventListener("click", () => setMode(btn.dataset.mode)));

  els.toggleSettingsBtn.addEventListener("click", () => {
    const hidden = els.paramsDrawer.classList.toggle("hidden");
    els.toggleSettingsBtn.setAttribute("aria-expanded", String(!hidden));
  });

  els.attachBtn.addEventListener("click", () => els.imageFile.click());
  els.imageFile.addEventListener("change", () => {
    const file = els.imageFile.files && els.imageFile.files[0];
    if (!file) {
      els.imagePreviewWrap.classList.add("hidden");
      return;
    }
    els.refFileName.textContent = file.name;
    const reader = new FileReader();
    reader.onload = () => {
      els.imagePreview.src = reader.result;
      els.imagePreviewWrap.classList.remove("hidden");
      setMode("image");
    };
    reader.readAsDataURL(file);
  });

  els.clearImageBtn.addEventListener("click", () => {
    els.imageFile.value = "";
    els.imagePreview.src = "";
    els.imagePreviewWrap.classList.add("hidden");
  });

  els.promptInput.addEventListener("input", () => {
    els.clearPromptBtn.hidden = !els.promptInput.value.trim();
  });

  els.clearPromptBtn.addEventListener("click", () => {
    els.promptInput.value = "";
    els.clearPromptBtn.hidden = true;
    els.promptInput.focus();
  });

  els.promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      els.generateForm.requestSubmit();
    }
  });

  if (els.saveKeyBtn && els.accessKeyInput) {
    els.accessKeyInput.value = getAccessKey();
    els.saveKeyBtn.addEventListener("click", () => {
      localStorage.setItem(ACCESS_STORAGE_KEY, els.accessKeyInput.value.trim());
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
        if (!file) throw new Error("Please attach a PNG/JPG/WEBP reference image for Image-to-Video.");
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
        job = await apiFetch("/api/generate/image", { method: "POST", body: formData });
      }
      startPolling(job.job_id);
    } catch (err) {
      showError(err.message);
    }
  });

  [els.widthInput, els.heightInput, els.framesInput, els.fpsInput, els.stepsInput, els.guidanceInput].forEach((el) =>
    el.addEventListener("input", updateSettingsSummary)
  );
  els.gallerySearch.addEventListener("input", renderGallery);
  els.galleryFilters.forEach((btn) =>
    btn.addEventListener("click", () => {
      galleryFilter = btn.dataset.filter || "all";
      els.galleryFilters.forEach((b) => b.classList.toggle("active", b === btn));
      renderGallery();
    })
  );

  applyTheme(localStorage.getItem(THEME_STORAGE_KEY) || "black");
  updateSettingsSummary();
  refreshStatus();
})();
