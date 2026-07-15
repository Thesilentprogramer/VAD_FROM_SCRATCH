(() => {
  const $ = (id) => document.getElementById(id);

  const modelEl = $("model");
  const inputMode = $("inputMode");
  const fileEl = $("file");
  const runBtn = $("runBtn");
  const status = $("status");
  const decision = $("decision");
  const showPipeline = $("showPipeline");
  const uploadBox = $("uploadBox");
  const micBox = $("micBox");
  const micBtn = $("micBtn");

  const onset = $("onset");
  const offset = $("offset");
  const hangover = $("hangover");
  $("onsetVal").textContent = Number(onset.value).toFixed(2);
  $("offsetVal").textContent = Number(offset.value).toFixed(2);
  $("hangVal").textContent = hangover.value;
  onset.oninput = () => ($("onsetVal").textContent = Number(onset.value).toFixed(2));
  offset.oninput = () => ($("offsetVal").textContent = Number(offset.value).toFixed(2));
  hangover.oninput = () => ($("hangVal").textContent = hangover.value);

  let lastResult = null;
  let micStream = null;
  let micAudioCtx = None;
  let micProcessor = None;
  let micActive = false;

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const tab = btn.dataset.tab;
      $("panel-live").classList.toggle("hidden", tab !== "live");
      $("panel-analysis").classList.toggle("hidden", tab !== "analysis");
      $("panel-benchmark").classList.toggle("hidden", tab !== "benchmark");
      if (tab === "benchmark") loadBenchmark();
    });
  });

  inputMode.addEventListener("change", () => {
    const mic = inputMode.value === "mic";
    uploadBox.classList.toggle("hidden", mic);
    micBox.classList.toggle("hidden", !mic);
    runBtn.classList.toggle("hidden", mic);
  });

  showPipeline.addEventListener("change", () => {
    $("pipeline").style.display = showPipeline.checked ? "grid" : "none";
  });

  function fsmFields(fd) {
    fd.append("onset_threshold", onset.value);
    fd.append("offset_threshold", offset.value);
    fd.append("hangover_frames", hangover.value);
    fd.append("model", modelEl.value);
  }

  async function runUpload() {
    const file = fileEl.files?.[0];
    if (!file) {
      status.textContent = "Choose an audio file first";
      return;
    }
    status.textContent = "Running…";
    const fd = new FormData();
    fd.append("file", file);
    fsmFields(fd);
    const res = await fetch("/api/infer", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok || data.error) {
      status.textContent = data.error || "Inference failed";
      return;
    }
    lastResult = data;
    renderResult(data);
    status.textContent = `Done · ${data.summary.inference_ms} ms · ${data.model}`;
  }

  runBtn.addEventListener("click", () => runUpload().catch((e) => (status.textContent = String(e))));

  function renderResult(data) {
    const speech = data.summary.final_decision === "SPEECH";
    decision.textContent = data.summary.final_decision;
    decision.classList.toggle("speech", speech);

    drawWave($("waveCanvas"), data.waveform.t, data.waveform.y, data.labels, data.times);
    drawProbs($("probCanvas"), data.times, data.probs, Number(onset.value));

    const p = data.pipeline || {};
    $("s-raw").textContent = `${p.raw_audio?.sample_rate || "?"} Hz · ${p.raw_audio?.n_samples || "?"} samp`;
    $("s-frame").textContent = `${p.framing?.n_frames || "?"} × ${p.framing?.frame_ms || 25}ms`;
    $("s-feat").textContent = `${p.features?.type || "?"} · mel ${JSON.stringify(p.features?.mel_shape || [])}`;
    $("s-model").textContent = `${p.model?.name || "?"} · p=${(p.model?.last_prob || 0).toFixed(2)}`;
    $("s-fsm").textContent = p.fsm?.state || "—";
    $("s-out").textContent = p.output?.decision || "—";
    document.querySelectorAll(".stage").forEach((el) => el.classList.add("on"));

    // Analysis
    const s = data.summary;
    $("stats").innerHTML = `
      <div>Speech ${s.speech_pct}%</div>
      <div>Segments ${s.n_segments}</div>
      <div>Avg ${s.avg_segment_s}s</div>
      <div>Duration ${data.duration_s}s</div>`;
    drawWave($("analysisWave"), data.waveform.t, data.waveform.y, data.labels, data.times, true);
    const tbody = $("segTable").querySelector("tbody");
    tbody.innerHTML = (data.segments || [])
      .map((seg, i) => `<tr><td>${i + 1}</td><td>${seg.start}</td><td>${seg.end}</td><td>${seg.duration}</td></tr>`)
      .join("");
  }

  function drawWave(canvas, t, y, labels, times, colorRegions = false) {
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.height;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#171e26";
    ctx.fillRect(0, 0, w, h);

    if (colorRegions && labels && times && times.length) {
      const dur = t[t.length - 1] || 1;
      for (let i = 0; i < labels.length; i++) {
        if (!labels[i]) continue;
        const x0 = ((times[i] || 0) / dur) * w;
        const x1 = ((times[Math.min(i + 1, times.length - 1)] || dur) / dur) * w;
        ctx.fillStyle = "rgba(62,207,142,0.15)";
        ctx.fillRect(x0, 0, Math.max(1, x1 - x0), h);
      }
    }

    if (!y || !y.length) return;
    const min = Math.min(...y);
    const max = Math.max(...y);
    const span = max - min || 1;
    ctx.strokeStyle = "#8fd6b5";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let i = 0; i < y.length; i++) {
      const x = (i / (y.length - 1)) * w;
      const yy = h - ((y[i] - min) / span) * (h - 8) - 4;
      if (i === 0) ctx.moveTo(x, yy);
      else ctx.lineTo(x, yy);
    }
    ctx.stroke();
  }

  function drawProbs(canvas, times, probs, thr) {
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.height;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#171e26";
    ctx.fillRect(0, 0, w, h);
    if (!probs || !probs.length) return;

    const thrY = h - thr * (h - 8) - 4;
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#f0a35e";
    ctx.beginPath();
    ctx.moveTo(0, thrY);
    ctx.lineTo(w, thrY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = "#7eb6ff";
    ctx.beginPath();
    for (let i = 0; i < probs.length; i++) {
      const x = (i / (probs.length - 1)) * w;
      const yy = h - probs[i] * (h - 8) - 4;
      if (i === 0) ctx.moveTo(x, yy);
      else ctx.lineTo(x, yy);
    }
    ctx.stroke();
  }

  async function toggleMic() {
    if (micActive) {
      stopMic();
      return;
    }
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    micAudioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
    const source = micAudioCtx.createMediaStreamSource(micStream);
    const bufferSize = 4096;
    micProcessor = micAudioCtx.createScriptProcessor(bufferSize, 1, 1);
    let pending = [];
    const target = 16000; // ~1s
    micProcessor.onaudioprocess = async (e) => {
      if (!micActive) return;
      const input = e.inputBuffer.getChannelData(0);
      pending.push(new Float32Array(input));
      const total = pending.reduce((a, b) => a + b.length, 0);
      if (total < target) return;
      const merged = new Float32Array(total);
      let o = 0;
      for (const chunk of pending) {
        merged.set(chunk, o);
        o += chunk.length;
      }
      pending = [];
      const blob = new Blob([merged.buffer], { type: "application/octet-stream" });
      const fd = new FormData();
      fd.append("file", blob, "chunk.pcm");
      fsmFields(fd);
      fd.append("sample_rate", String(micAudioCtx.sampleRate || 16000));
      try {
        const res = await fetch("/api/infer_chunk", { method: "POST", body: fd });
        const data = await res.json();
        if (res.ok && !data.error) {
          lastResult = data;
          renderResult(data);
          status.textContent = `Mic · ${data.summary.final_decision} · p=${(data.pipeline.model.last_prob || 0).toFixed(2)}`;
        }
      } catch (err) {
        status.textContent = String(err);
      }
    };
    source.connect(micProcessor);
    micProcessor.connect(micAudioCtx.destination);
    micActive = true;
    micBtn.textContent = "Stop mic";
    micBtn.classList.add("live");
    status.textContent = "Mic live…";
  }

  function stopMic() {
    micActive = false;
    try { micProcessor?.disconnect(); } catch (_) {}
    try { micStream?.getTracks().forEach((t) => t.stop()); } catch (_) {}
    try { micAudioCtx?.close(); } catch (_) {}
    micBtn.textContent = "Start mic";
    micBtn.classList.remove("live");
    status.textContent = "Mic stopped";
  }

  micBtn.addEventListener("click", () => toggleMic().catch((e) => (status.textContent = String(e))));

  async function loadBenchmark() {
    const res = await fetch("/api/benchmark");
    const data = await res.json();
    const tbody = $("benchTable").querySelector("tbody");
    tbody.innerHTML = (data.benchmark_table || [])
      .map((r) => {
        if (r.error) return `<tr><td>${r.model}</td><td colspan="6">${r.error}</td></tr>`;
        return `<tr>
          <td>${r.model}</td>
          <td>${r.f1 ?? "—"}</td>
          <td>${r.precision ?? "—"}</td>
          <td>${r.recall ?? "—"}</td>
          <td>${r.der ?? "—"}</td>
          <td>${r.size_mb ?? "—"} MB</td>
          <td>${r.latency_ms ?? "—"} ms</td>
        </tr>`;
      })
      .join("");
    $("benchNote").textContent = data.dataset
      ? `Source: ${data.dataset}. Replace with LibriParty Colab numbers after V3 eval.`
      : "";
    drawSnr($("snrCanvas"), data.f1_vs_snr || {});
  }

  function drawSnr(canvas, series) {
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.height;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#171e26";
    ctx.fillRect(0, 0, w, h);
    const names = Object.keys(series);
    if (!names.length) {
      ctx.fillStyle = "#8b9aab";
      ctx.fillText("No F1 vs SNR data yet", 16, 28);
      return;
    }
    const snrs = ["0", "5", "10", "20"];
    const colors = ["#3ecf8e", "#7eb6ff", "#f0a35e", "#e85d5d"];
    names.forEach((name, ni) => {
      const vals = snrs.map((s) => series[name]?.[s] ?? 0);
      ctx.strokeStyle = colors[ni % colors.length];
      ctx.beginPath();
      vals.forEach((v, i) => {
        const x = 40 + (i / (snrs.length - 1)) * (w - 60);
        const y = h - 30 - v * (h - 50);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.fillStyle = colors[ni % colors.length];
      ctx.fillText(name, 48 + ni * 110, 18);
    });
    ctx.fillStyle = "#8b9aab";
    snrs.forEach((s, i) => {
      const x = 40 + (i / (snrs.length - 1)) * (w - 60);
      ctx.fillText(`${s} dB`, x - 10, h - 10);
    });
  }

  fetch("/api/health")
    .then((r) => r.json())
    .then((h) => {
      status.textContent = `Ready · models: ${(h.models || []).join(", ")}`;
    })
    .catch(() => {});
})();
