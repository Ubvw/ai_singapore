const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const previewWrap = document.getElementById("preview-wrap");
const preview = document.getElementById("preview");
const analyzeBtn = document.getElementById("analyze-btn");
const statusEl = document.getElementById("status");
const casesGrid = document.getElementById("cases-grid");
const casesEmpty = document.getElementById("cases-empty");
const lowConfidenceEl = document.getElementById("low-confidence");
const analysisContent = document.getElementById("analysis-content");
const sizeWarning = document.getElementById("size-warning");
const clinicalContext = document.getElementById("clinical-context");
const retrievalNoteEl = document.getElementById("retrieval-note");
const scoreHintEl = document.getElementById("score-hint");

const MAX_BYTES = 10 * 1024 * 1024;
let selectedFile = null;

function setStatus(msg) {
  statusEl.textContent = msg || "";
}

function similarityBadgeClass(pct) {
  if (pct >= 80) return "high";
  if (pct >= 50) return "mid";
  return "low";
}

function parseAnalysisSections(text) {
  const headings = [
    { key: "tissue", title: "Tissue classification", icon: "🧬", re: /\*\*Tissue Classification\*\*:?\s*([\s\S]*?)(?=\*\*Key Findings\*\*|$)/i },
    { key: "findings", title: "Key findings", icon: "🔍", re: /\*\*Key Findings\*\*:?\s*([\s\S]*?)(?=\*\*Recommended Next Steps\*\*|$)/i },
    { key: "next", title: "Recommended next steps", icon: "📋", re: /\*\*Recommended Next Steps\*\*:?\s*([\s\S]*?)(?=Note:|$)/i },
  ];
  const sections = [];
  for (const h of headings) {
    const m = text.match(h.re);
    if (m) {
      sections.push({ title: h.title, icon: h.icon, body: m[1].trim() });
    }
  }
  let disclaimer = "";
  const noteMatch = text.match(/Note:\s*([\s\S]*)$/i);
  if (noteMatch) disclaimer = noteMatch[0].trim();

  if (sections.length === 0) {
    return { html: `<div class="block">${escapeHtml(text)}</div>`, disclaimer: "" };
  }
  let html = "";
  for (const s of sections) {
    html += `<section><h3><span aria-hidden="true">${s.icon}</span> ${escapeHtml(s.title)}</h3><p>${escapeHtml(s.body)}</p></section>`;
  }
  return { html, disclaimer };
}

function escapeHtml(s) {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderAnalysis(text) {
  const { html, disclaimer } = parseAnalysisSections(text);
  const disc =
    disclaimer ||
    "This analysis is AI-generated and not a clinical diagnosis. Always consult a qualified pathologist.";
  analysisContent.innerHTML =
    html +
    `<p class="disclaimer">⚠ ${escapeHtml(disc)}</p>`;
  analysisContent.classList.remove("muted");
}

function renderCases(cases, lowFlag, retrievalNote, textRerankApplied) {
  retrievalNoteEl.textContent = "";
  retrievalNoteEl.classList.add("hidden");
  scoreHintEl.textContent = "";
  scoreHintEl.classList.add("hidden");

  if (textRerankApplied) {
    scoreHintEl.textContent =
      "Match % is a combined image + text score (after filtering by minimum text agreement).";
    scoreHintEl.classList.remove("hidden");
  }

  if (retrievalNote) {
    retrievalNoteEl.textContent = retrievalNote;
    retrievalNoteEl.classList.remove("hidden");
  }

  casesGrid.innerHTML = "";
  if (!cases || cases.length === 0) {
    casesEmpty.classList.remove("hidden");
    if (retrievalNote) {
      casesEmpty.textContent = "No cases passed the text agreement filter.";
    } else {
      casesEmpty.textContent = "Upload an image and run analysis to see matches.";
    }
    lowConfidenceEl.classList.add("hidden");
    return;
  }
  casesEmpty.textContent = "Upload an image and run analysis to see matches.";
  casesEmpty.classList.add("hidden");
  if (lowFlag) {
    lowConfidenceEl.textContent =
      "Low confidence match — interpret with caution (top similarity below 50%).";
    lowConfidenceEl.classList.remove("hidden");
  } else {
    lowConfidenceEl.classList.add("hidden");
  }

  for (const c of cases) {
    const card = document.createElement("article");
    card.className = "case-card";
    const pct = typeof c.similarity === "number" ? c.similarity : parseFloat(c.similarity);
    const badgeClass = similarityBadgeClass(pct);
    const img = document.createElement("img");
    img.src = c.patch_url || "";
    img.alt = `Similar case rank ${c.rank}`;
    img.loading = "lazy";
    const body = document.createElement("div");
    body.className = "case-body";
    const extra =
      c.image_similarity != null && c.text_similarity != null
        ? `<div class="case-source">Img ${escapeHtml(String(c.image_similarity))}% · text↔patch ${escapeHtml(String(c.text_similarity))}%</div>`
        : "";
    body.innerHTML = `
      <span class="badge ${badgeClass}">${pct}% match</span>
      <div class="case-meta">${escapeHtml(c.label || "")}</div>
      <div class="case-meta" style="font-weight:500">${escapeHtml(c.cancer_type || "")}</div>
      <div class="case-source">${escapeHtml(c.source || "")}</div>
      ${extra}
    `;
    card.appendChild(img);
    card.appendChild(body);
    casesGrid.appendChild(card);
  }
}

function onFile(file) {
  if (!file) return;
  const okType = /image\/(jpeg|png)/i.test(file.type) || /\.(jpe?g|png)$/i.test(file.name);
  if (!okType) {
    setStatus("Please choose a JPG or PNG file.");
    return;
  }
  if (file.size > MAX_BYTES) {
    setStatus("File is too large (max 10 MB).");
    return;
  }
  selectedFile = file;
  const url = URL.createObjectURL(file);
  preview.src = url;
  preview.onload = () => URL.revokeObjectURL(url);
  previewWrap.classList.remove("hidden");
  analyzeBtn.disabled = false;
  setStatus("");

  const img = new Image();
  img.onload = () => {
    if (img.width < 100 || img.height < 100) {
      sizeWarning.classList.remove("hidden");
    } else {
      sizeWarning.classList.add("hidden");
    }
  };
  img.src = url;
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

["dragenter", "dragover"].forEach((ev) => {
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((ev) => {
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  });
});

dropzone.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  onFile(f);
});

fileInput.addEventListener("change", () => {
  const f = fileInput.files && fileInput.files[0];
  onFile(f);
});

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  analyzeBtn.disabled = true;
  setStatus("Searching database and generating analysis — may take 60–90s on CPU…");
  casesGrid.innerHTML = "";
  casesEmpty.classList.add("hidden");
  lowConfidenceEl.classList.add("hidden");
  analysisContent.innerHTML = "";
  analysisContent.classList.add("muted");
  analysisContent.textContent = "Waiting for server…";

  const fd = new FormData();
  fd.append("file", selectedFile);
  const ctx = (clinicalContext && clinicalContext.value.trim()) || "";
  if (ctx) {
    fd.append("clinical_context", ctx);
  }

  try {
    const res = await fetch("/analyze", { method: "POST", body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const d = data.detail;
      const msg =
        typeof d === "string"
          ? d
          : Array.isArray(d)
            ? d.map((x) => x.msg || x).join("; ")
            : res.statusText || "Request failed";
      throw new Error(msg);
    }
    renderCases(
      data.similar_cases || [],
      data.low_confidence_match,
      data.retrieval_note || null,
      Boolean(data.text_rerank_applied)
    );
    renderAnalysis(data.analysis || "");
    setStatus("");
  } catch (err) {
    setStatus(err.message || "Something went wrong. Try again.");
    analysisContent.textContent = "";
    analysisContent.classList.add("muted");
  } finally {
    analyzeBtn.disabled = false;
  }
});
