(() => {
  "use strict";

  const form = document.querySelector("#render-form");
  const sofaSelect = document.querySelector("#sofa-select");
  const sofaPath = document.querySelector("#sofa-path");
  const sofaUpload = document.querySelector("#sofa-upload");
  const sofaFile = document.querySelector("#sofa-file");
  const sofaHint = document.querySelector("#sofa-hint");
  const audioFile = document.querySelector("#audio-file");
  const audioInfo = document.querySelector("#audio-info");
  const renderButton = document.querySelector("#render-button");
  const formError = document.querySelector("#form-error");
  const progressArea = document.querySelector("#progress-area");
  const progressElement = document.querySelector("#progress");
  const progressPercent = document.querySelector("#progress-percent");
  const progressMessage = document.querySelector("#progress-message");
  const resultArea = document.querySelector("#result-area");
  const audioPreview = document.querySelector("#audio-preview");
  const canvas = document.querySelector("#orbit-viz");
  const context = canvas.getContext("2d");
  const period = document.querySelector("#period");
  const azimuth = document.querySelector("#azimuth-offset");
  const elevation = document.querySelector("#elevation");
  const gain = document.querySelector("#gain-db");
  const startTime = document.querySelector("#start-time");
  const endTime = document.querySelector("#end-time");
  const outputFormat = document.querySelector("#output-format");
  const bitrateWrap = document.querySelector("#bitrate-wrap");
  const bitrate = document.querySelector("#bitrate");
  const previewOption = document.querySelector("#preview");
  const crossoverHz = document.querySelector("#crossover-hz");
  const preserveBass = document.querySelector("#preserve-bass");
  const preserveStereoLows = document.querySelector("#preserve-stereo-lows");
  const dryMix = document.querySelector("#dry-mix");
  const bassBoostDb = document.querySelector("#bass-boost-db");
  const bassFreqHz = document.querySelector("#bass-freq-hz");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  let selectedAudio = null;
  let audioDuration = 0;
  let config = null;
  let pollController = null;
  let activeJobId = null;
  let analysis = null;
  let animationId = 0;

  // Live preview (Web Audio API) state.
  let livePreviewActive = false;
  let liveCtx = null;
  let liveSource = null;
  const liveNodes = [];

  const parameterControls = [period, azimuth, elevation, gain, startTime, endTime, crossoverHz, dryMix, bassBoostDb, bassFreqHz];
  const booleanControls = [preserveBass, preserveStereoLows];

  function showError(message) {
    formError.textContent = message;
    formError.hidden = !message;
  }

  function updateReadouts() {
    document.querySelector("#period-value").value = `${Number(period.value).toFixed(1)} s`;
    document.querySelector("#azimuth-offset-value").value = `${azimuth.value}°`;
    document.querySelector("#elevation-value").value = `${elevation.value}°`;
    document.querySelector("#gain-db-value").value = `${Number(gain.value).toFixed(1)} dB`;
    document.querySelector("#start-time-value").value = `${Number(startTime.value).toFixed(1)} s`;
    const endVal = Number(endTime.value);
    document.querySelector("#end-time-value").value = endVal >= audioDuration ? "full" : `${endVal.toFixed(1)} s`;
    document.querySelector("#crossover-hz-value").value = `${crossoverHz.value} Hz`;
    document.querySelector("#dry-mix-value").value = Number(dryMix.value).toFixed(2);
    document.querySelector("#bass-boost-db-value").value = `${Number(bassBoostDb.value).toFixed(1)} dB`;
    document.querySelector("#bass-freq-hz-value").value = `${bassFreqHz.value} Hz`;
  }

  function updateRenderButton() {
    renderButton.disabled = !selectedAudio || !sofaSelect.value;
    livePreviewToggle.disabled = !selectedAudio;
    if (!sofaSelect.value) {
      sofaHint.textContent = "Choose or upload a SOFA HRTF profile before rendering.";
    } else {
      sofaHint.textContent = "";
    }
  }

  function populateSofaChoices(files, selectedPath = "") {
    sofaSelect.replaceChildren();
    if (files.length === 0) {
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = "No SOFA files — upload one below";
      placeholder.disabled = true;
      sofaSelect.append(placeholder);
      sofaSelect.value = "";
    } else {
      for (const item of files) {
        const option = document.createElement("option");
        option.value = item.name;
        option.textContent = item.name;
        option.dataset.path = item.path;
        sofaSelect.append(option);
      }
    }
    // Always show both the dropdown and the upload option
    sofaUpload.hidden = false;
    sofaSelect.hidden = false;
    if (selectedPath) {
      const matching = [...sofaSelect.options].find((item) => item.dataset.path === selectedPath);
      if (matching) sofaSelect.value = matching.value;
    }
    sofaPath.textContent = sofaSelect.selectedOptions[0]?.dataset.path || "";
    updateRenderButton();
  }

  async function loadConfig() {
    const response = await fetch("/api/config");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not load configuration.");
    config = data;
    populateSofaChoices(data.sofa_files);
  }

  function setAudioDuration(duration) {
    audioDuration = duration;
    startTime.max = duration.toFixed(1);
    endTime.max = duration.toFixed(1);
    startTime.disabled = false;
    endTime.disabled = false;
    startTime.value = "0";
    endTime.value = duration.toFixed(1);
    updateReadouts();
    const file = selectedAudio;
    audioInfo.textContent = `${file.name} · ${duration.toFixed(1)} seconds`;
    updateRenderButton();
  }

  function loadAudioMetadata(file) {
    const url = URL.createObjectURL(file);
    const audio = new Audio();
    audio.preload = "metadata";
    audio.onloadedmetadata = () => {
      if (Number.isFinite(audio.duration)) setAudioDuration(audio.duration);
      else audioInfo.textContent = `${file.name} · duration unavailable`;
      URL.revokeObjectURL(url);
    };
    audio.onerror = () => {
      audioInfo.textContent = `${file.name} · duration unavailable`;
      startTime.disabled = true;
      endTime.disabled = true;
      URL.revokeObjectURL(url);
    };
    audio.src = url;
  }

  function drawVisualization() {
    if (!analysis) return;
    const width = canvas.width;
    const height = canvas.height;
    const mid = Math.floor(height / 2);
    context.clearRect(0, 0, width, height);
    context.fillStyle = "#121720";
    context.fillRect(0, 0, width, height);
    context.strokeStyle = "#34404d";
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(0, mid + 0.5);
    context.lineTo(width, mid + 0.5);
    context.stroke();

    const count = Math.min(analysis.left.length, analysis.right.length);
    const step = width / Math.max(count, 1);
    const amplitude = (height / 2) - 7;
    for (let index = 0; index < count; index += 1) {
      const x = index * step;
      const barWidth = Math.max(1, step * 0.78);
      context.fillStyle = "#4a9eff";
      const leftHeight = Math.max(1, analysis.left[index] * amplitude);
      context.fillRect(x, mid - leftHeight, barWidth, leftHeight);
      context.fillStyle = "#8b77ff";
      const rightHeight = Math.max(1, analysis.right[index] * amplitude);
      context.fillRect(x, mid + 1, barWidth, rightHeight);
    }

    const total = audioPreview.duration || 0;
    if (total > 0) {
      const x = Math.min(width - 1, Math.max(0, (audioPreview.currentTime / total) * width));
      context.strokeStyle = "#f4f7fb";
      context.lineWidth = 2;
      context.beginPath();
      context.moveTo(x, 0);
      context.lineTo(x, height);
      context.stroke();
    }
    if (!reducedMotion.matches && !resultArea.hidden) {
      animationId = window.requestAnimationFrame(drawVisualization);
    }
  }

  async function pollJob(jobId, signal) {
    while (!signal.aborted) {
      const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { signal });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Could not read render status.");
      progressElement.value = data.progress;
      progressPercent.textContent = `${Math.round(data.progress * 100)}%`;
      progressMessage.textContent = data.message;
      if (data.state === "done") {
        await showResult(jobId, data.duration_seconds);
        return;
      }
      if (data.state === "error") throw new Error(data.error || data.message || "Render failed.");
      await new Promise((resolve, reject) => {
        const timer = window.setTimeout(resolve, 500);
        signal.addEventListener("abort", () => {
          window.clearTimeout(timer);
          reject(new DOMException("Polling cancelled", "AbortError"));
        }, { once: true });
      });
    }
  }

  async function showResult(jobId, duration) {
    const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/analysis`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not load orbit analysis.");
    analysis = data;
    audioPreview.src = `/api/jobs/${encodeURIComponent(jobId)}/preview`;
    document.querySelector("#download-link").href = `/api/jobs/${encodeURIComponent(jobId)}/result`;
    document.querySelector("#result-duration").textContent =
      `${duration.toFixed(1)} seconds · 50 ms energy buckets`;
    resultArea.hidden = false;
    window.cancelAnimationFrame(animationId);
    drawVisualization();
    audioPreview.addEventListener("timeupdate", drawVisualization);
  }

  async function uploadSofa(file) {
    sofaHint.textContent = "Uploading and validating SOFA file…";
    const body = new FormData();
    body.append("file", file);
    const response = await fetch("/api/sofa", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "SOFA upload failed.");
    await loadConfig();
    populateSofaChoices(config.sofa_files, data.path);
    sofaHint.textContent = "SOFA profile ready.";
  }

  sofaSelect.addEventListener("change", () => {
    sofaPath.textContent = sofaSelect.selectedOptions[0]?.dataset.path || "";
    updateRenderButton();
  });

  sofaFile.addEventListener("change", async () => {
    const file = sofaFile.files[0];
    if (!file) return;
    try {
      await uploadSofa(file);
    } catch (error) {
      sofaHint.textContent = error.message || "SOFA upload failed.";
    }
  });

  audioFile.addEventListener("change", () => {
    selectedAudio = audioFile.files[0] || null;
    startTime.disabled = !selectedAudio;
    endTime.disabled = !selectedAudio;
    if (!selectedAudio) {
      audioDuration = 0;
      audioInfo.textContent = "No audio selected";
      startTime.max = "0";
      endTime.max = "0";
      updateReadouts();
      updateRenderButton();
      return;
    }
    audioInfo.textContent = `Reading duration for ${selectedAudio.name}…`;
    loadAudioMetadata(selectedAudio);
  });

  for (const control of parameterControls) {
    control.addEventListener("input", () => {
      if (control === startTime && Number(endTime.value) <= Number(startTime.value)) {
        endTime.value = Math.min(audioDuration, Number(startTime.value) + 0.1).toFixed(1);
      }
      if (control === endTime && Number(endTime.value) <= Number(startTime.value)) {
        startTime.value = Math.max(0, Number(endTime.value) - 0.1).toFixed(1);
      }
      updateReadouts();
      document.querySelectorAll(".preset").forEach((button) => button.classList.remove("active"));
    });
  }

  function applyPreset(preset) {
    period.value = preset.period;
    azimuth.value = preset.azimuth_offset;
    elevation.value = preset.elevation;
    if (Number.isFinite(preset.crossover_hz)) crossoverHz.value = preset.crossover_hz;
    if (Number.isFinite(preset.dry_mix)) dryMix.value = preset.dry_mix;
    if (Number.isFinite(preset.bass_boost_db)) bassBoostDb.value = preset.bass_boost_db;
    if (Number.isFinite(preset.bass_freq_hz)) bassFreqHz.value = preset.bass_freq_hz;
    preserveBass.checked = preset.preserve_bass !== false;
    preserveStereoLows.checked = preset.preserve_stereo_lows === true;
    updateReadouts();
  }

  document.querySelectorAll(".preset").forEach((button) => {
    button.addEventListener("click", () => {
      const preset = config?.presets.find((item) => item.name === button.dataset.preset);
      if (!preset) return;
      applyPreset(preset);
      document.querySelectorAll(".preset").forEach((item) => item.classList.toggle("active", item === button));
    });
  });

  outputFormat.addEventListener("change", () => {
    bitrateWrap.hidden = outputFormat.value === "wav";
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!selectedAudio || !sofaSelect.value) {
      sofaHint.textContent = sofaSelect.value ? "" : "Choose or upload a SOFA HRTF profile first.";
      return;
    }
    if (pollController) pollController.abort();
    pollController = new AbortController();
    const signal = pollController.signal;
    activeJobId = null;
    resultArea.hidden = true;
    showError("");
    progressArea.hidden = false;
    progressElement.value = 0;
    progressPercent.textContent = "0%";
    progressMessage.textContent = "Uploading audio…";
    renderButton.disabled = true;

    const body = new FormData();
    body.append("file", selectedAudio);
    body.append("sofa", sofaSelect.value);
    body.append("period", period.value);
    body.append("azimuth_offset", azimuth.value);
    body.append("elevation", elevation.value);
    body.append("gain_db", gain.value);
    body.append("start_time", startTime.value);
    // Send blank for end_time if it's at the full duration (or 0) to mean "until end"
    const endTimeValue = endTime.value;
    const shouldUseFullDuration = !endTimeValue || Number(endTimeValue) >= audioDuration || Number(endTimeValue) <= Number(startTime.value);
    body.append("end_time", shouldUseFullDuration ? "" : endTimeValue);
    body.append("normalize", "true");
    body.append("output_format", outputFormat.value);
    body.append("bitrate", bitrate.value);
    body.append("preview_seconds", previewOption.checked ? "15" : "");
    body.append("crossover_hz", crossoverHz.value);
    body.append("preserve_bass", preserveBass.checked ? "true" : "false");
    body.append("preserve_stereo_lows", preserveStereoLows.checked ? "true" : "false");
    body.append("dry_mix", dryMix.value);
    body.append("bass_boost_db", bassBoostDb.value);
    body.append("bass_freq_hz", bassFreqHz.value);

    try {
      const response = await fetch("/api/render", { method: "POST", body, signal });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Could not start render.");
      activeJobId = data.job_id;
      await pollJob(activeJobId, signal);
    } catch (error) {
      if (error.name === "AbortError") return;
      showError(error instanceof TypeError ? "Server unreachable — is the backend running?" : error.message);
      progressMessage.textContent = "Render did not complete.";
    } finally {
      if (pollController?.signal === signal) {
        pollController = null;
        renderButton.disabled = !selectedAudio || !sofaSelect.value;
      }
    }
  });

  document.querySelector("#new-render").addEventListener("click", () => {
    if (activeJobId) fetch(`/api/jobs/${encodeURIComponent(activeJobId)}`, { method: "DELETE" }).catch(() => {});
    activeJobId = null;
    analysis = null;
    resultArea.hidden = true;
    progressArea.hidden = true;
    showError("");
  });

  reducedMotion.addEventListener?.("change", () => {
    window.cancelAnimationFrame(animationId);
    if (analysis) drawVisualization();
  });

  // ---------- Live preview (Web Audio API) ----------
  function teardownLivePreview() {
    try {
      if (liveSource) {
        liveSource.onended = null;
        liveSource.stop();
        liveSource.disconnect();
      }
    } catch (e) {}
    for (const node of liveNodes) {
      try { node.disconnect(); } catch (e) {}
    }
    liveNodes.length = 0;
    liveSource = null;
    if (liveCtx) {
      try { liveCtx.close(); } catch (e) {}
      liveCtx = null;
    }
    livePreviewActive = false;
    livePreviewToggle.textContent = "Live preview";
    livePreviewToggle.classList.remove("active");
  }

  function toMonoBuffer(buffer) {
    if (buffer.numberOfChannels === 1) return buffer;
    const mono = liveCtx.createBuffer(1, buffer.length, buffer.sampleRate);
    const left = buffer.getChannelData(0);
    const right = buffer.getChannelData(1);
    const out = mono.getChannelData(0);
    for (let i = 0; i < buffer.length; i += 1) out[i] = (left[i] + right[i]) * 0.5;
    return mono;
  }

  async function startLivePreview(file) {
    teardownLivePreview();
    if (!window.AudioContext && !window.webkitAudioContext) {
      showError("Web Audio API is not available in this browser.");
      return;
    }
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    liveCtx = new AudioCtor();
    try {
      const fileBuffer = await file.arrayBuffer();
      const buffer = await liveCtx.decodeAudioData(fileBuffer);
      buildAndPlay(buffer);
    } catch (error) {
      showError("Could not decode audio for live preview.");
      teardownLivePreview();
    }
  }

  function buildAndPlay(buffer) {
    const ctx = liveCtx;
    const master = ctx.createGain();
    master.gain.value = 0.7;
    master.connect(ctx.destination);
    liveNodes.push(master);

    // Bass shelf EQ applied to the full mix before the destination.
    const shelf = ctx.createBiquadFilter();
    shelf.type = "lowshelf";
    shelf.frequency.value = Number(bassFreqHz.value);
    shelf.gain.value = Number(bassBoostDb.value);
    shelf.connect(master);
    liveNodes.push(shelf);

    // Zero-phase-style split: lows stay centered, highs orbit through a panner.
    const lowPass = ctx.createBiquadFilter();
    lowPass.type = "lowpass";
    lowPass.frequency.value = Number(crossoverHz.value);
    const highPass = ctx.createBiquadFilter();
    highPass.type = "highpass";
    highPass.frequency.value = Number(crossoverHz.value);

    const panner = ctx.createPanner();
    panner.panningModel = "equalpower";
    panner.distanceModel = "inverse";
    panner.refDistance = 1;
    panner.maxDistance = 100;
    panner.connect(master);
    liveNodes.push(lowPass, highPass, panner);

    const mono = toMonoBuffer(buffer);
    const source = ctx.createBufferSource();
    source.buffer = mono;
    source.loop = true;
    source.connect(lowPass);
    source.connect(highPass);
    liveSource = source;
    liveNodes.push(source);

    // Orbit the panner position over time.
    let angle = 0;
    const radius = 4;
    const tick = () => {
      if (!livePreviewActive) return;
      angle += 0.015;
      const x = Math.sin(angle) * radius;
      const z = -Math.cos(angle) * radius;
      panner.positionX.value = x;
      panner.positionY.value = 0;
      panner.positionZ.value = z;
      animationId = requestAnimationFrame(tick);
    };
    tick();

    source.start(0);
    livePreviewActive = true;
    livePreviewToggle.textContent = "Stop live preview";
    livePreviewToggle.classList.add("active");

    source.onended = () => {
      if (livePreviewActive) teardownLivePreview();
    };
  }

  livePreviewToggle.addEventListener("click", () => {
    if (livePreviewActive) {
      teardownLivePreview();
      return;
    }
    if (!selectedAudio) return;
    startLivePreview(selectedAudio);
  });

  document.addEventListener("visibilitychange", () => {
    if (liveCtx) {
      if (document.hidden) liveCtx.suspend();
      else liveCtx.resume();
    }
  });

  window.addEventListener("beforeunload", teardownLivePreview);

  updateReadouts();
  loadConfig().catch((error) => {
    sofaHint.textContent = error.message || "Could not connect to the local renderer.";
    sofaUpload.hidden = false;
    updateRenderButton();
  });
})();
