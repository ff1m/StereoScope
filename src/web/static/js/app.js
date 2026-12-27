/* StereoScope front-end: tabs, lightbox, disparity slider, point-cloud canvas viewer,
   detection boxes overlay and interactive ROI distance measurement. */

(function () {
  "use strict";

  const state = { pc: null, pcJob: null, roiMode: false };

  /* ----------------------------- helpers ----------------------------- */
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  /* ----------------------------- tabs ------------------------------- */
  function initTabs(root) {
    const buttons = $$(".tab-btn", root);
    const panels = $$(".tab-panel", root);
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        buttons.forEach((b) => b.classList.remove("is-active"));
        panels.forEach((p) => p.classList.remove("is-active"));
        btn.classList.add("is-active");
        const panel = panels.find((p) => p.dataset.panel === btn.dataset.tab);
        if (panel) {
          panel.classList.add("is-active");
          if (btn.dataset.tab === "cloud") initPointCloud(root);
          if (btn.dataset.tab === "objects") refreshOverlay(root);
        }
      });
    });
  }

  /* ---------------------------- lightbox ---------------------------- */
  function initLightbox(root) {
    $$("img.zoomable", root).forEach((img) => {
      img.addEventListener("click", () => {
        const lb = $("#lightbox");
        const lbImg = $("#lightbox-img");
        if (!lb || !lbImg) return;
        lbImg.src = img.src;
        lb.hidden = false;
      });
    });
  }
  const lbClose = $("#lightbox-close");
  if (lbClose) {
    lbClose.addEventListener("click", () => { $("#lightbox").hidden = true; });
  }
  const lightbox = $("#lightbox");
  if (lightbox) {
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) lightbox.hidden = true;
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && lightbox && !lightbox.hidden) lightbox.hidden = true;
  });

  /* ------------------------ disparity slider ------------------------ */
  function initDisparitySlider(root) {
    const slider = $("#disp-slider", root);
    const overlay = $("#disp-raw-overlay", root);
    if (!slider || !overlay) return;
    const update = () => { overlay.style.opacity = String(slider.value / 100); };
    slider.addEventListener("input", update);
    update();
  }

  /* ----------------------- 3D point-cloud viewer -------------------- */
  function initPointCloud(root) {
    const canvas = $("#pc-canvas", root);
    const stage = $("#roi-stage", root);
    if (!canvas || !stage) return;
    const job = stage.dataset.job;
    if (state.pcJob === job && state.pc) return;
    state.pcJob = job;

    fetch(`/web/jobs/${job}/viewer.json`)
      .then((r) => { if (!r.ok) throw new Error("viewer data unavailable"); return r.json(); })
      .then((data) => {
        state.pc = createPointCloudViewer(canvas, data);
      })
      .catch((err) => {
        const ctx = canvas.getContext("2d");
        ctx.fillStyle = "#8ea0bd";
        ctx.font = "14px system-ui";
        ctx.fillText("Point cloud unavailable: " + err.message, 24, 40);
      });
  }

  function createPointCloudViewer(canvas, data) {
    const points = data.points || [];
    const colors = data.colors || null;
    const n = points.length;
    if (!n) return null;

    // centre and normalise
    let cx = 0, cy = 0, cz = 0;
    for (const p of points) { cx += p[0]; cy += p[1]; cz += p[2]; }
    cx /= n; cy /= n; cz /= n;
    const centered = new Float32Array(n * 3);
    const radii = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const x = points[i][0] - cx, y = points[i][1] - cy, z = points[i][2] - cz;
      centered[i * 3] = x; centered[i * 3 + 1] = y; centered[i * 3 + 2] = z;
      radii[i] = Math.sqrt(x * x + y * y + z * z);
    }
    const sorted = Array.from(radii).sort((a, b) => a - b);
    const radius = sorted[Math.floor(0.95 * (n - 1))] || 1;

    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    const view = { yaw: -0.6, pitch: 0.35, zoom: 1 };

    const frame = [],
      sortedIdx = new Array(n),
      projX = new Float32Array(n),
      projY = new Float32Array(n),
      projZ = new Float32Array(n);
    for (let i = 0; i < n; i++) sortedIdx[i] = i;

    function render() {
      const cosY = Math.cos(view.yaw), sinY = Math.sin(view.yaw);
      const cosP = Math.cos(view.pitch), sinP = Math.sin(view.pitch);
      const baseScale = (Math.min(W, H) * 0.42 / radius) * view.zoom;
      const halfW = W / 2, halfH = H / 2;
      for (let i = 0; i < n; i++) {
        const x = centered[i * 3], y = centered[i * 3 + 1], z = centered[i * 3 + 2];
        // yaw around Y, pitch around X
        const x1 = x * cosY + z * sinY;
        const z1 = -x * sinY + z * cosY;
        const y2 = y * cosP - z1 * sinP;
        const z2 = y * sinP + z1 * cosP;
        projX[i] = halfW + x1 * baseScale;
        projY[i] = halfH - y2 * baseScale;
        projZ[i] = z2;
      }
      sortedIdx.sort((a, b) => projZ[b] - projZ[a]); // far to near

      // background
      ctx.fillStyle = "#070b16";
      ctx.fillRect(0, 0, W, H);

      const size = n > 12000 ? 1 : 2;
      for (let k = 0; k < n; k++) {
        const i = sortedIdx[k];
        const sx = projX[i], sy = projY[i];
        if (sx < 0 || sx >= W || sy < 0 || sy >= H) continue;
        if (colors) {
          const c = colors[i];
          ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`;
        } else {
          const t = Math.max(0, Math.min(1, (projZ[i] / radius + 1) / 2));
          ctx.fillStyle = `hsl(${180 + t * 100}, 70%, ${35 + t * 35}%)`;
        }
        ctx.fillRect(sx, sy, size, size);
      }
      // axes hint
      ctx.strokeStyle = "rgba(142,160,189,0.25)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(14, H - 14); ctx.lineTo(54, H - 14);
      ctx.moveTo(14, H - 14); ctx.lineTo(14, H - 54);
      ctx.stroke();
      ctx.fillStyle = "rgba(142,160,189,0.8)";
      ctx.font = "11px monospace";
      ctx.fillText("X", 58, H - 10);
      ctx.fillText("Y", 10, H - 58);

      // legend
      ctx.fillStyle = "rgba(142,160,189,0.7)";
      ctx.font = "11px system-ui";
      ctx.fillText(`${n.toLocaleString()} points`, W - 96, 20);
    }

    let dragging = false, lastX = 0, lastY = 0, raf = null;
    function schedule() {
      if (raf) return;
      raf = requestAnimationFrame(() => { raf = null; render(); });
    }
    canvas.addEventListener("pointerdown", (e) => {
      dragging = true; lastX = e.clientX; lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      view.yaw += (e.clientX - lastX) * 0.008;
      view.pitch = Math.max(-1.45, Math.min(1.45, view.pitch + (e.clientY - lastY) * 0.008));
      lastX = e.clientX; lastY = e.clientY;
      schedule();
    });
    const endDrag = () => { dragging = false; };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      view.zoom = Math.max(0.3, Math.min(4, view.zoom * (e.deltaY > 0 ? 0.9 : 1.1)));
      schedule();
    }, { passive: false });
    canvas.addEventListener("dblclick", () => {
      view.yaw = -0.6; view.pitch = 0.35; view.zoom = 1; schedule();
    });
    render();
    return { render, view };
  }

  /* ------------------- objects overlay + ROI measure ---------------- */
  function getStage(root) { return $("#roi-stage", root); }

  function refreshOverlay(root) {
    const stage = getStage(root);
    if (!stage) return;
    const overlay = $("#roi-overlay", root);
    const img = $("#roi-image", root);
    const tbody = $("#objects-body", root);
    if (!overlay || !img) return;
    overlay.innerHTML = "";
    if (!img.complete || !img.naturalWidth) {
      img.addEventListener("load", () => refreshOverlay(root), { once: true });
      return;
    }
    const nw = img.naturalWidth, nh = img.naturalHeight;
    const rows = $$("tr.object-row", tbody);
    rows.forEach((tr, idx) => {
      let box;
      try { box = JSON.parse(tr.dataset.box); } catch (e) { return; }
      if (!Array.isArray(box) || box.length !== 4) return;
      const isRoi = tr.classList.contains("measure-row");
      const label = $(".obj-label", tr) ? $(".obj-label", tr).textContent : "obj";
      const distCell = tr.children[2] ? tr.children[2].textContent.trim() : "";
      const div = document.createElement("div");
      div.className = "bbox" + (isRoi ? " roi" : "");
      div.style.left = (100 * box[0] / nw) + "%";
      div.style.top = (100 * box[1] / nh) + "%";
      div.style.width = (100 * Math.max(0, box[2] - box[0]) / nw) + "%";
      div.style.height = (100 * Math.max(0, box[3] - box[1]) / nh) + "%";
      const tag = document.createElement("span");
      tag.className = "bbox-tag";
      tag.textContent = `${label} ${distCell}`;
      div.appendChild(tag);
      div.dataset.rowIndex = String(idx);
      overlay.appendChild(div);

      tr.addEventListener("mouseenter", () => div.classList.add("highlight"));
      tr.addEventListener("mouseleave", () => div.classList.remove("highlight"));
    });
  }

  function initRoi(root) {
    const stage = getStage(root);
    if (!stage) return;
    const img = $("#roi-image", root);
    const overlay = $("#roi-overlay", root);
    const toggle = $("#roi-toggle", root);
    const hint = $("#roi-hint", root);
    if (!stage || !img || !overlay || !toggle) return;
    const jobId = stage.dataset.job;

    refreshOverlay(root);

    toggle.addEventListener("click", () => {
      state.roiMode = !state.roiMode;
      toggle.classList.toggle("is-active", state.roiMode);
      stage.classList.toggle("measuring", state.roiMode);
      if (hint) hint.textContent = state.roiMode
        ? "Drag a rectangle over the object you want to measure."
        : "Click, then drag a box on the image to measure its distance.";
    });

    let drawing = null, startX = 0, startY = 0, drawEl = null;

    stage.addEventListener("mousedown", (e) => {
      if (!state.roiMode || e.target.closest(".bbox")) return;
      e.preventDefault();
      const rect = stage.getBoundingClientRect();
      startX = e.clientX - rect.left;
      startY = e.clientY - rect.top;
      drawing = true;
      drawEl = document.createElement("div");
      drawEl.className = "roi-draw";
      overlay.appendChild(drawEl);
    });
    stage.addEventListener("mousemove", (e) => {
      if (!drawing || !drawEl) return;
      const rect = stage.getBoundingClientRect();
      const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
      const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
      drawEl.style.left = Math.min(startX, x) + "px";
      drawEl.style.top = Math.min(startY, y) + "px";
      drawEl.style.width = Math.abs(x - startX) + "px";
      drawEl.style.height = Math.abs(y - startY) + "px";
      drawEl.dataset.endX = x; drawEl.dataset.endY = y;
    });
    const finish = async (e) => {
      if (!drawing) return;
      drawing = false;
      const rect = stage.getBoundingClientRect();
      const endClientX = e.clientX ?? 0, endClientY = e.clientY ?? 0;
      let endX = endClientX - rect.left, endY = endClientY - rect.top;
      if (drawEl && drawEl.dataset.endX) { endX = parseFloat(drawEl.dataset.endX); endY = parseFloat(drawEl.dataset.endY); }
      const x0 = Math.min(startX, endX), x1 = Math.max(startX, endX);
      const y0 = Math.min(startY, endY), y1 = Math.max(startY, endY);
      if (drawEl) drawEl.remove();
      drawEl = null;
      if (x1 - x0 < 6 || y1 - y0 < 6) return;
      const sx = img.naturalWidth / rect.width, sy = img.naturalHeight / rect.height;
      const box = [
        Math.round(Math.max(0, x0 * sx)), Math.round(Math.max(0, y0 * sy)),
        Math.round(Math.min(img.naturalWidth, x1 * sx)), Math.round(Math.min(img.naturalHeight, y1 * sy)),
      ];
      const dims = $$(".roi-draw", root);
      dims.forEach((d) => d.remove());
      try {
        const resp = await fetch("/web/measure", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ job_id: jobId, box }),
        });
        if (!resp.ok) throw new Error("measure failed");
        const html = await resp.text();
        const tbody = $("#objects-body", root);
        const empty = $(".empty-row", tbody);
        if (empty) empty.remove();
        tbody.insertAdjacentHTML("beforeend", html);
        refreshOverlay(root);
        if (hint) hint.textContent = "Region measured — listed as 'manual ROI' in the table.";
      } catch (err) {
        if (hint) hint.textContent = "Measurement failed: " + err.message;
      }
    };
    stage.addEventListener("mouseup", finish);
    stage.addEventListener("mouseleave", finish);
  }

  /* ----------------------- upload form helpers ---------------------- */
  function initUploadForm(root) {
    const form = $("#upload-form", root);
    if (!form) return;
    const dropzones = $$(".dropzone", form);
    dropzones.forEach((dz) => {
      const input = dz.querySelector("input[type=file]");
      if (!input) return;
      const nameEl = dz.querySelector(".dz-name");
      const showName = () => {
        if (input.files && input.files[0]) {
          nameEl.textContent = input.files[0].name;
          dz.classList.add("has-file");
        } else {
          dz.classList.remove("has-file");
        }
      };
      input.addEventListener("change", showName);
      ["dragover", "dragenter"].forEach((ev) => dz.addEventListener(ev, (e) => {
        e.preventDefault(); dz.classList.add("dragover");
      }));
      ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => {
        e.preventDefault(); dz.classList.remove("dragover");
      }));
      dz.addEventListener("drop", (e) => {
        const files = e.dataTransfer && e.dataTransfer.files;
        if (files && files.length) {
          const dt = new DataTransfer();
          dt.items.add(files[0]);
          input.files = dt.files;
          showName();
        }
      });
    });
    const calibInput = $("#calib-input", form);
    const calibName = $("#calib-name", form);
    if (calibInput && calibName) {
      calibInput.addEventListener("change", () => {
        calibName.textContent = (calibInput.files && calibInput.files[0])
          ? calibInput.files[0].name : "No calibration → relative depth only";
      });
    }
  }

  /* ------------------------- results init --------------------------- */
  function initResults(root) {
    if (!root || !root.classList.contains("results")) return;
    initTabs(root);
    initLightbox(root);
    initDisparitySlider(root);
    initRoi(root);
    state.pc = null; state.pcJob = null;
  }

  document.addEventListener("DOMContentLoaded", () => {
    initUploadForm(document);
    const results = $("#results");
    if (results && results.children.length) initResults(results);
  });

  document.body.addEventListener("htmx:afterSwap", (e) => {
    const target = e.detail && e.detail.target ? e.detail.target : null;
    if (target && target.id === "results") {
      initResults(target);
      target.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  });

  document.body.addEventListener("htmx:responseError", (e) => {
    const target = $("#results");
    if (target) {
      target.innerHTML = '<div class="callout warn">The server returned an error while analysing this pair.</div>';
    }
    console.error("htmx error", e.detail);
  });
})();
