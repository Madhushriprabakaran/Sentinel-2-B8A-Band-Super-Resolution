/* Sentinel-2 B8A Band Super-Resolution Research Dashboard */

const $ = (id) => document.getElementById(id);

const state = {
  uploadMode: "stacked",
  hasResult: false,
};

async function fetchJSON(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (HTTP ${res.status})`);
  }
  return data;
}

function showError(message) {
  const box = $("error-box");
  box.textContent = message;
  box.classList.remove("hidden");
}

function clearError() {
  $("error-box").classList.add("hidden");
  $("error-box").textContent = "";
}

function setLoading(active) {
  $("loading-indicator").classList.toggle("hidden", !active);
  $("btn-reconstruct").disabled = active;
  $("btn-load-sample").disabled = active;
}

function renderPerformanceBarChart(summary) {
  const bicubicPsnr = summary.bicubic_5band.mean_psnr;
  const v3Psnr = summary.v3.mean_psnr;
  const bicubicSsim = summary.bicubic_5band.mean_ssim;
  const v3Ssim = summary.v3.mean_ssim;
  const bicubicSre = summary.bicubic_5band.mean_sre;
  const v3Sre = summary.v3.mean_sre;

  const W = 480;
  const H = 220;
  const padL = 50;
  const padR = 20;
  const padT = 24;
  const padB = 46;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const minY = 40;
  const maxY = 49;

  const bars = [
    {
      label: "Bicubic Interpolation",
      val: bicubicPsnr,
      color: "#82968A",
    },
    {
      label: "Proposed Spectral-Attention Model",
      val: v3Psnr,
      color: "#263A3A",
    },
  ];

  const ticks = [40, 42, 44, 46, 48];
  const grid = ticks
    .map((t) => {
      const y = padT + plotH - ((t - minY) / (maxY - minY)) * plotH;
      return `
        <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#D9D5CA" stroke-dasharray="3 3" />
        <text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#58615C" font-size="11">${t}</text>
      `;
    })
    .join("");

  const slotW = plotW / bars.length;
  const barW = 78;

  const barRects = bars
    .map((b, idx) => {
      const cx = padL + slotW * idx + slotW / 2;
      const clamped = Math.max(minY, Math.min(maxY, b.val));
      const h = ((clamped - minY) / (maxY - minY)) * plotH;
      const y = padT + plotH - h;
      return `
        <rect x="${cx - barW / 2}" y="${y}" width="${barW}" height="${h}" rx="5" fill="${b.color}" />
        <text x="${cx}" y="${y - 8}" text-anchor="middle" fill="#263A3A" font-size="12" font-weight="700">${b.val.toFixed(4)} dB</text>
        <text x="${cx}" y="${H - 16}" text-anchor="middle" fill="#303633" font-size="11.5" font-weight="600">${b.label}</text>
      `;
    })
    .join("");

  $("performance-chart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Bar chart comparing Bicubic Interpolation and Proposed Spectral-Attention Model PSNR">
      ${grid}
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#C5C0B3" />
      <text x="15" y="${padT + plotH / 2}" transform="rotate(-90 15 ${padT + plotH / 2})" text-anchor="middle" fill="#58615C" font-size="11">PSNR (dB)</text>
      ${barRects}
    </svg>
  `;

  $("chart-caption").textContent =
    `Bicubic: PSNR ${bicubicPsnr.toFixed(4)} dB, SSIM ${bicubicSsim.toFixed(4)}, SRE ${bicubicSre.toFixed(4)} dB | ` +
    `Proposed V3: PSNR ${v3Psnr.toFixed(4)} dB, SSIM ${v3Ssim.toFixed(4)}, SRE ${v3Sre.toFixed(4)} dB`;
}

async function loadOverviewMetrics() {
  try {
    const data = await fetchJSON("/api/overview");
    const s = data.validation_summary;
    $("metric-psnr").textContent = `${s.v3.mean_psnr.toFixed(4)} dB`;
    $("metric-psnr-delta").textContent = `+${s.v3.psnr_gain_vs_bicubic.toFixed(4)} dB vs Bicubic`;
    $("metric-ssim").textContent = s.v3.mean_ssim.toFixed(4);
    $("metric-ssim-delta").textContent = `+${s.v3.ssim_gain_vs_bicubic.toFixed(4)} vs Bicubic`;
    $("metric-sre").textContent = `${s.v3.mean_sre.toFixed(4)} dB`;
    $("metric-sre-delta").textContent = `+${s.v3.sre_gain_vs_bicubic.toFixed(4)} dB vs Bicubic`;

    renderPerformanceBarChart(s);
  } catch (err) {
    showError(`Unable to load evaluation metrics: ${err.message}`);
  }
}

function buildUploadFormData() {
  const formData = new FormData();
  formData.append("upload_mode", state.uploadMode);

  if (state.uploadMode === "stacked") {
    const file = $("stacked-file-input").files[0];
    if (!file) {
      throw new Error("Please select a 5-band GeoTIFF file before proceeding.");
    }
    formData.append("stacked_file", file);
  } else {
    const mapping = [
      ["b02_file", "file-b02", "B02"],
      ["b03_file", "file-b03", "B03"],
      ["b04_file", "file-b04", "B04"],
      ["b08_file", "file-b08", "B08"],
      ["b8a_file", "file-b8a", "B8A"],
    ];
    const missing = [];
    for (const [field, inputId, band] of mapping) {
      const f = $(inputId).files[0];
      if (!f) missing.push(band);
      else formData.append(field, f);
    }
    if (missing.length > 0) {
      throw new Error(`Missing required Sentinel-2 band(s): ${missing.join(", ")}.`);
    }
  }
  return formData;
}

function setLowResPreview(src, geo) {
  $("preview-lowres").src = src;
  $("preview-lowres").classList.remove("hidden");
  $("placeholder-lowres").classList.add("hidden");
  $("meta-input").textContent =
    `${geo.input_dimensions[0]}x${geo.input_dimensions[1]} px | ${geo.crs}`;

  const ratio = `${geo.input_dimensions[0]} / ${geo.input_dimensions[1]}`;
  $("compare-box-orig").style.aspectRatio = ratio;
  $("compare-box-recon").style.aspectRatio = ratio;

  $("compare-img-orig").src = src;
  $("compare-img-orig").classList.remove("hidden");
  $("compare-ph-orig").classList.add("hidden");
}

function setHighResResult(res) {
  state.hasResult = true;
  const g = res.geospatial;
  const p = res.previews;

  setLowResPreview(p.original_b8a, g);

  $("preview-highres").src = p.cnn_reconstructed;
  $("preview-highres").classList.remove("hidden");
  $("placeholder-highres").classList.add("hidden");
  $("meta-output").textContent =
    `${g.output_dimensions[0]}x${g.output_dimensions[1]} px | ${res.inference.tile_count} tiles | ${res.inference.inference_ms} ms`;

  $("compare-img-recon").src = p.cnn_reconstructed;
  $("compare-img-recon").classList.remove("hidden");
  $("compare-ph-recon").classList.add("hidden");

  const dl = $("btn-download");
  dl.href = res.download_url;
  dl.classList.remove("disabled");
  dl.setAttribute("aria-disabled", "false");

  const notice = $("upload-metrics-notice");
  notice.textContent =
    `${res.metrics_notice} Input CRS: ${g.crs}, pixel spacing ${g.input_pixel_size[0]} m -> ${g.output_pixel_size[0]} m.`;
  notice.classList.remove("hidden");
}

async function previewSelectedFiles() {
  clearError();
  let formData;
  try {
    formData = buildUploadFormData();
  } catch (_err) {
    return;
  }

  try {
    const preview = await fetchJSON("/api/preview", { method: "POST", body: formData });
    setLowResPreview(preview.original_b8a, preview.geospatial);
  } catch (err) {
    showError(err.message);
  }
}

function setupUploadControls() {
  document.querySelectorAll('input[name="upload_mode"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      state.uploadMode = radio.value;
      $("input-stacked-wrap").classList.toggle("hidden", state.uploadMode !== "stacked");
      $("input-separate-wrap").classList.toggle("hidden", state.uploadMode !== "separate");
      clearError();
    });
  });

  const stackedInput = $("stacked-file-input");
  const dropzone = $("stacked-dropzone");

  stackedInput.addEventListener("change", () => {
    const file = stackedInput.files[0];
    $("stacked-file-label").textContent = file
      ? `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`
      : "Expected channel order: Band 1 = B02, Band 2 = B03, Band 3 = B04, Band 4 = B08, Band 5 = B8A";
    if (file) previewSelectedFiles();
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      stackedInput.files = e.dataTransfer.files;
      stackedInput.dispatchEvent(new Event("change"));
    }
  });

  ["file-b02", "file-b03", "file-b04", "file-b08", "file-b8a"].forEach((id) => {
    $(id).addEventListener("change", previewSelectedFiles);
  });

  $("reconstruct-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();
    let formData;
    try {
      formData = buildUploadFormData();
    } catch (err) {
      showError(err.message);
      return;
    }

    formData.append("model_key", "v3");
    formData.append("include_v2", "false");

    setLoading(true);
    try {
      const result = await fetchJSON("/api/reconstruct", { method: "POST", body: formData });
      setHighResResult(result);
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(false);
    }
  });

  $("btn-load-sample").addEventListener("click", async () => {
    clearError();
    const formData = new FormData();
    formData.append("model_key", "v3");
    formData.append("include_v2", "false");

    setLoading(true);
    try {
      const result = await fetchJSON("/api/reconstruct/sample", { method: "POST", body: formData });
      setHighResResult(result);
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(false);
    }
  });

  $("compare-zoom").addEventListener("change", () => {
    const scale = Number($("compare-zoom").value);
    const widthVal = scale === 1 ? "100%" : `${scale * 100}%`;
    $("compare-box-orig").style.width = widthVal;
    $("compare-box-recon").style.width = widthVal;
  });

  // Synchronize pan/scroll across side-by-side comparison panels when zoomed
  let syncingScroll = false;
  const syncPair = [
    [$("compare-scroll-orig"), $("compare-scroll-recon")],
    [$("compare-scroll-recon"), $("compare-scroll-orig")],
  ];
  syncPair.forEach(([sourceEl, targetEl]) => {
    sourceEl.addEventListener("scroll", () => {
      if (syncingScroll) return;
      syncingScroll = true;
      targetEl.scrollLeft = sourceEl.scrollLeft;
      targetEl.scrollTop = sourceEl.scrollTop;
      syncingScroll = false;
    });
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  setupUploadControls();
  await loadOverviewMetrics();
});
