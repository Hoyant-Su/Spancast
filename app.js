const MODELS = [
  { name: "SmolLM3-3B", family: "HuggingFace SmolLM", size: "3B", sizeNum: 3.0, tier: "small", ar: 3.36, tau: 8.17, itl: 1.08, speedup: 3.11 },
  { name: "Phi-4-mini", family: "Microsoft Phi", size: "3.8B", sizeNum: 3.8, tier: "small", ar: 3.80, tau: 7.81, itl: 1.30, speedup: 2.92 },
  { name: "Falcon3-7B", family: "TII Falcon", size: "7B", sizeNum: 7.0, tier: "small", ar: 5.79, tau: 8.30, itl: 1.50, speedup: 3.86 },
  { name: "OLMo-2-7B", family: "AI2 OLMo", size: "7B", sizeNum: 7.0, tier: "small", ar: 6.03, tau: 6.79, itl: 1.80, speedup: 3.35 },
  { name: "EXAONE-3.5-7.8B", family: "LG EXAONE", size: "7.8B", sizeNum: 7.8, tier: "small", ar: 6.26, tau: 6.59, itl: 1.79, speedup: 3.50 },
  { name: "Qwen3-8B", family: "Alibaba Qwen3", size: "8B", sizeNum: 8.0, tier: "small", ar: 6.61, tau: 6.98, itl: 1.90, speedup: 3.48 },
  { name: "Llama-3.1-8B", family: "Meta Llama", size: "8B", sizeNum: 8.0, tier: "small", ar: 6.16, tau: 7.49, itl: 1.64, speedup: 3.76 },
  { name: "OpenCoder-8B", family: "OpenCoder", size: "8B", sizeNum: 8.0, tier: "small", ar: 6.02, tau: 8.15, itl: 1.52, speedup: 3.96 },
  { name: "Granite-3.3-8B", family: "IBM Granite", size: "8B", sizeNum: 8.0, tier: "small", ar: 6.94, tau: 8.12, itl: 1.88, speedup: 3.69 },
  { name: "InternLM3-8B", family: "Shanghai AI Lab", size: "8B", sizeNum: 8.0, tier: "small", ar: 7.28, tau: 6.20, itl: 2.17, speedup: 3.35 },
  { name: "Yi-1.5-9B", family: "01.AI Yi", size: "9B", sizeNum: 9.0, tier: "small", ar: 7.62, tau: 9.17, itl: 1.75, speedup: 4.35 },
  { name: "Qwen3-14B", family: "Alibaba Qwen3", size: "14B", sizeNum: 14.0, tier: "large", ar: 11.03, tau: 7.17, itl: 2.93, speedup: 3.76 },
  { name: "StarCoder2-15B", family: "BigCode StarCoder2", size: "15B", sizeNum: 15.0, tier: "large", ar: 12.11, tau: 9.02, itl: 2.41, speedup: 5.02 },
  { name: "Gemma-3-27B", family: "Google Gemma", size: "27B", sizeNum: 27.0, tier: "large", ar: 21.06, tau: 10.31, itl: 4.35, speedup: 4.84 },
  { name: "Muse-Glimmer-30B", family: "Meta Muse", size: "30B", sizeNum: 30.0, tier: "large", ar: 21.16, tau: 7.61, itl: 5.80, speedup: 3.65 },
  { name: "Qwen2.5-32B", family: "Alibaba Qwen2.5", size: "32B", sizeNum: 32.0, tier: "large", ar: 24.26, tau: 6.88, itl: 5.68, speedup: 4.27 },
  { name: "GLM-4-32B", family: "Zhipu GLM", size: "32B", sizeNum: 32.0, tier: "large", ar: 24.14, tau: 7.83, itl: 5.33, speedup: 4.53 },
];

let currentMetric = "speedup";
let currentTier = "all";
let tableSortKey = null;
let tableSortDir = "desc";

function getTierRows() {
  return currentTier === "all" ? MODELS.slice() : MODELS.filter((m) => m.tier === currentTier);
}

function getChartRows() {
  const rows = getTierRows();
  if (currentMetric === "speedup") rows.sort((a, b) => b.speedup - a.speedup);
  else if (currentMetric === "tau") rows.sort((a, b) => b.tau - a.tau);
  else rows.sort((a, b) => b.ar - a.ar);
  return rows;
}

function renderChart() {
  const host = document.getElementById("interactive-chart");
  const rows = getChartRows();
  const meanTau = rows.reduce((acc, r) => acc + r.tau, 0) / rows.length;
  const minSpd = Math.min(...rows.map((r) => r.speedup));
  const maxSpd = Math.max(...rows.map((r) => r.speedup));

  let legendHtml = "";
  if (currentMetric === "itl") {
    legendHtml = `
      <div class="chart-legend">
        <span><i class="legend-dot" style="background:#cbd5e1"></i>AR ITL</span>
        <span><i class="legend-dot" style="background:#2563eb"></i>Spancast ITL (ms/tok)</span>
      </div>`;
  } else if (currentMetric === "tau") {
    legendHtml = `
      <div class="chart-legend">
        <span><i class="legend-dot" style="background:#10b981"></i>Mean accepted tokens / step (<span class="math-var">&tau;</span>)</span>
      </div>`;
  } else {
    legendHtml = `
      <div class="chart-legend">
        <span><i class="legend-dot" style="background:#2563eb"></i>Wall-clock speedup over AR</span>
      </div>`;
  }

  let html = `
    <div class="chart-header">
      <div class="chart-summary">
        <span>Subset: <strong>${rows.length} models</strong></span>
        <span>Mean <span class="math-var">&tau;</span>: <strong>${meanTau.toFixed(2)}</strong></span>
        <span>Speedup: <strong>${minSpd.toFixed(2)}&times;&ndash;${maxSpd.toFixed(2)}&times;</strong></span>
      </div>
      ${legendHtml}
    </div>`;

  if (currentMetric === "itl") {
    const maxAr = Math.max(...rows.map((r) => r.ar));
    rows.forEach((r) => {
      const arPct = (r.ar / maxAr) * 100;
      const spPct = (r.itl / maxAr) * 100;
      html += `
        <div class="bar-row">
          <div class="bar-name" title="${r.name}">${r.name}</div>
          <div class="bar-track">
            <div class="bar-fill ar" style="width:${arPct.toFixed(1)}%"></div>
            <div class="bar-fill sp" style="width:${spPct.toFixed(1)}%"></div>
          </div>
          <div class="bar-val"><span class="val-sp">${r.itl.toFixed(2)}</span> <span class="val-sep">/</span> <span class="val-ar">${r.ar.toFixed(1)} ms</span></div>
        </div>`;
    });
  } else if (currentMetric === "tau") {
    const maxTau = 11.0;
    rows.forEach((r) => {
      const pct = (r.tau / maxTau) * 100;
      html += `
        <div class="bar-row">
          <div class="bar-name" title="${r.name}">${r.name}</div>
          <div class="bar-track">
            <div class="bar-fill tau" style="width:${pct.toFixed(1)}%"></div>
          </div>
          <div class="bar-val">${r.tau.toFixed(2)} tok</div>
        </div>`;
    });
  } else {
    const maxSpdAxis = 5.4;
    rows.forEach((r) => {
      const pct = (r.speedup / maxSpdAxis) * 100;
      html += `
        <div class="bar-row">
          <div class="bar-name" title="${r.name}">${r.name}</div>
          <div class="bar-track">
            <div class="bar-fill speedup" style="width:${pct.toFixed(1)}%"></div>
          </div>
          <div class="bar-val">${r.speedup.toFixed(2)}&times;</div>
        </div>`;
    });
  }

  host.innerHTML = html;
}

function renderTable() {
  const tbody = document.getElementById("results-tbody");
  const rows = getTierRows();
  if (tableSortKey) {
    rows.sort((a, b) => {
      const diff = a[tableSortKey] - b[tableSortKey];
      return tableSortDir === "asc" ? diff : -diff;
    });
  }
  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td><strong>${r.name}</strong></td>
        <td>${r.family}</td>
        <td class="num">${r.size}</td>
        <td class="num">${r.ar.toFixed(2)}</td>
        <td class="num"><strong>${r.tau.toFixed(2)}</strong></td>
        <td class="num"><strong>${r.itl.toFixed(2)}</strong></td>
        <td class="num"><span class="speed-badge">${r.speedup.toFixed(2)}&times;</span></td>
      </tr>`
    )
    .join("");
}

document.querySelectorAll("#metric-pills .pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#metric-pills .pill").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentMetric = btn.dataset.metric;
    renderChart();
  });
});

document.querySelectorAll("#tier-pills .pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#tier-pills .pill").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentTier = btn.dataset.tier;
    renderChart();
    renderTable();
  });
});

// Table sorting
document.querySelectorAll(".results-table th.sortable").forEach((th) => {
  th.addEventListener("click", () => {
    const key = th.dataset.sort;
    if (tableSortKey === key) {
      tableSortDir = tableSortDir === "desc" ? "asc" : "desc";
    } else {
      tableSortKey = key;
      tableSortDir = key === "itl" ? "asc" : "desc";
    }
    document.querySelectorAll(".results-table th.sortable").forEach((h) => {
      h.classList.remove("sorted", "sorted-asc", "sorted-desc");
    });
    th.classList.add("sorted", tableSortDir === "asc" ? "sorted-asc" : "sorted-desc");
    renderTable();
  });
});

// Copy buttons
document.querySelectorAll(".copy-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const target = document.getElementById(btn.dataset.copy);
    if (!target) return;
    const orig = btn.textContent;
    try {
      await navigator.clipboard.writeText(target.textContent.trim());
      btn.textContent = "Copied!";
      setTimeout(() => {
        btn.textContent = orig;
      }, 1500);
    } catch {
      btn.textContent = "Failed";
      setTimeout(() => {
        btn.textContent = orig;
      }, 1500);
    }
  });
});

// Lightbox
const lightbox = document.getElementById("lightbox");
const lbImg = document.getElementById("lightbox-img");
const lbCap = document.getElementById("lightbox-cap");
const lbClose = document.getElementById("lightbox-close");

function closeLightbox() {
  lightbox.classList.remove("open");
  lightbox.setAttribute("aria-hidden", "true");
}

document.querySelectorAll(".fig-zoom").forEach((btn) => {
  btn.addEventListener("click", () => {
    lbImg.src = btn.dataset.src;
    lbImg.alt = btn.dataset.caption || "";
    lbCap.textContent = btn.dataset.caption || "";
    lightbox.classList.add("open");
    lightbox.setAttribute("aria-hidden", "false");
  });
});

lbClose.addEventListener("click", closeLightbox);
lightbox.addEventListener("click", (e) => {
  if (e.target === lightbox) closeLightbox();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeLightbox();
});

// Active nav highlight on scroll
const navLinks = Array.from(document.querySelectorAll("#nav-links a"));
const sections = navLinks
  .map((a) => document.querySelector(a.getAttribute("href")))
  .filter(Boolean);

if ("IntersectionObserver" in window && sections.length) {
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          const id = entry.target.getAttribute("id");
          navLinks.forEach((a) => {
            a.classList.toggle("active", a.getAttribute("href") === `#${id}`);
          });
        }
      });
    },
    { rootMargin: "-25% 0px -65% 0px" }
  );
  sections.forEach((sec) => observer.observe(sec));
}

renderChart();
renderTable();
