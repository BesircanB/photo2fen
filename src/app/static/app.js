/* Step 5b + 5c: photo2fen phone web app (plain JS, zero external libraries). */
(() => {
  const FILES = "abcdefgh";
  const CORNER_LABELS = ["a8", "h8", "h1", "a1"];
  const MAX_UPLOAD_SIDE = 1280;
  const MAX_LIVE_SIDE = 1024;
  const LIVE_FRAME_GAP_MS = 220;

  // Retry once on transient TLS/hotspot socket resets ("Failed to fetch")
  async function fetchWithRetry(url, options) {
    try {
      return await fetch(url, options);
    } catch (err) {
      await new Promise((r) => setTimeout(r, 250));
      return await fetch(url, options);
    }
  }

  // Clean Staunton-style SVG piece shapes (viewBox 0 0 45 45)
  function pieceSvgMarkup(letter) {
    const isWhite = letter === letter.toUpperCase();
    const fill = isWhite ? "#ffffff" : "#1c1f24";
    const stroke = "#15171a";
    const detail = isWhite ? "#15171a" : "#e8ecef";
    const type = letter.toUpperCase();

    const shapes = {
      P: `
        <path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z"
          fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>`,
      R: `
        <g fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          <path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5"/>
          <path d="M34 14l-3 3H14l-3-3"/>
          <path d="M31 17v12.5H14V17"/>
          <path d="M31 29.5l1.5 2.5h-20l1.5-2.5"/>
          <path d="M11 14h23" fill="none" stroke="${detail}" stroke-width="1.3"/>
        </g>`,
      N: `
        <g fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          <path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/>
          <path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3"/>
          <circle cx="15" cy="15.5" r="1.2" fill="${detail}" stroke="none"/>
          <path d="M9.5 25.5a.5.5 0 1 1-1 0 .5.5 0 1 1 1 0z" fill="${detail}" stroke="none"/>
        </g>`,
      B: `
        <g fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          <path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/>
          <path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/>
          <circle cx="22.5" cy="8" r="2.5"/>
          <path d="M17.5 26h10M15 30h15m-7.5-14.5v5M20 18h5" fill="none" stroke="${detail}" stroke-width="1.5"/>
        </g>`,
      Q: `
        <g fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="6" cy="12" r="2.3"/>
          <circle cx="14" cy="9" r="2.3"/>
          <circle cx="22.5" cy="8" r="2.3"/>
          <circle cx="31" cy="9" r="2.3"/>
          <circle cx="39" cy="12" r="2.3"/>
          <path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z"/>
          <path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/>
          <path d="M11.5 30c3.5-1 18.5-1 22 0M12 33.5c6-1 15-1 21 0" fill="none" stroke="${detail}" stroke-width="1.3"/>
        </g>`,
      K: `
        <g fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          <path d="M22.5 11.63V6M20 8h5" fill="none" stroke="${stroke}" stroke-width="2"/>
          <path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/>
          <path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/>
          <path d="M11.5 30c5.5-3 15.5-3 21 0m-21 3.5c5.5-3 15.5-3 21 0m-21 3.5c5.5-3 15.5-3 21 0" fill="none" stroke="${detail}" stroke-width="1.3"/>
        </g>`,
    };
    return shapes[type] || "";
  }

  // App state
  const state = {
    mode: "photo",          // "photo" | "live"
    sessionId: null,
    turn: "w",
    fen: null,
    pieces: {},
    sure: true,
    corners: null,          // [[x, y], ...] normalized 0..1
    cornersDirty: false,
    check: null,
    analysis: null,
    photoUrl: null,
    imageWidth: 0,
    imageHeight: 0,
    selectedSquare: null,
    busy: false,
    timing: "",
    // Live mode state
    liveId: null,
    liveRunning: false,
    liveStream: null,
    liveTimer: null,
    liveUserFlipped: false,
    liveSimBlob: null,
    liveSimUrl: null,
    liveSimW: 0,
    liveSimH: 0,
  };

  // DOM refs
  const $ = (id) => document.getElementById(id);
  const modePhoto = $("modePhoto");
  const modeLive = $("modeLive");
  const photoControls = $("photoControls");
  const liveControls = $("liveControls");
  const startLiveBtn = $("startLiveBtn");
  const resetLiveBtn = $("resetLiveBtn");
  const simFrameInput = $("simFrameInput");
  const simRepeatBtn = $("simRepeatBtn");
  const liveSection = $("liveSection");
  const liveVideo = $("liveVideo");
  const liveSimImg = $("liveSimImg");
  const liveOverlay = $("liveOverlay");
  const liveHint = $("liveHint");
  const liveMeta = $("liveMeta");
  const cameraInput = $("cameraInput");
  const galleryInput = $("galleryInput");
  const turnWhite = $("turnWhite");
  const turnBlack = $("turnBlack");
  const flipBtn = $("flipBtn");
  const statusDot = $("statusDot");
  const statusText = $("statusText");
  const emptyState = $("emptyState");
  const alertsEl = $("alerts");
  const boardSection = $("boardSection");
  const moveLabel = $("moveLabel");
  const moveValue = $("moveValue");
  const evalBadge = $("evalBadge");
  const evalFillWhite = $("evalFillWhite");
  const evalBarText = $("evalBarText");
  const chessboardSvg = $("chessboard");
  const piecePicker = $("piecePicker");
  const pickerTitle = $("pickerTitle");
  const pickerGrid = $("pickerGrid");
  const pickerClose = $("pickerClose");
  const fenText = $("fenText");
  const copyFenBtn = $("copyFenBtn");
  const lichessLink = $("lichessLink");
  const timingLine = $("timingLine");
  const cornersSection = $("cornersSection");
  const cornersSub = $("cornersSub");
  const applyCornersBtn = $("applyCornersBtn");
  const photoPreview = $("photoPreview");
  const cornersOverlay = $("cornersOverlay");

  function setStatus(text, mode = "ok") {
    statusText.textContent = text;
    statusDot.className = "dot" + (mode === "busy" ? " busy" : mode === "err" ? " err" : "");
    state.busy = mode === "busy";
  }

  function piecesToFen(pieces) {
    const rows = [];
    for (let rank = 8; rank >= 1; rank--) {
      let row = "";
      let empty = 0;
      for (let f = 0; f < 8; f++) {
        const sq = FILES[f] + rank;
        if (pieces[sq]) {
          if (empty > 0) {
            row += String(empty);
            empty = 0;
          }
          row += pieces[sq];
        } else {
          empty++;
        }
      }
      if (empty > 0) row += String(empty);
      rows.push(row);
    }
    return rows.join("/");
  }

  function flipPieces(pieces) {
    const out = {};
    for (const [sq, p] of Object.entries(pieces)) {
      const f = 7 - FILES.indexOf(sq[0]);
      const r = 9 - parseInt(sq[1], 10);
      out[FILES[f] + r] = p;
    }
    return out;
  }

  function squareToXY(sq) {
    const col = FILES.indexOf(sq[0]);
    const row = 8 - parseInt(sq[1], 10);
    return { col, row, x: col * 100, y: row * 100 };
  }

  // Resize big phone photos on the phone before sending over Wi-Fi
  async function shrinkPhoto(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        const scale = Math.min(1, MAX_UPLOAD_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
        const w = Math.max(1, Math.round(img.naturalWidth * scale));
        const h = Math.max(1, Math.round(img.naturalHeight * scale));
        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(img, 0, 0, w, h);
        URL.revokeObjectURL(url);
        canvas.toBlob(
          (blob) => {
            if (!blob) return reject(new Error("Could not encode photo."));
            resolve({ blob, width: w, height: h });
          },
          "image/jpeg",
          0.88
        );
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error("Could not open this image."));
      };
      img.src = url;
    });
  }

  async function handlePhotoSelected(file) {
    if (!file) return;
    closePicker();
    setStatus("Reading photo…", "busy");
    try {
      const { blob, width, height } = await shrinkPhoto(file);
      if (state.photoUrl) URL.revokeObjectURL(state.photoUrl);
      state.photoUrl = URL.createObjectURL(blob);
      state.imageWidth = width;
      state.imageHeight = height;

      const form = new FormData();
      form.append("file", blob, "board.jpg");
      form.append("turn", state.turn);

      const resp = await fetchWithRetry("/api/analyze", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Server error");

      applyPhotoResponse(data);
      setStatus("Ready", "ok");
    } catch (err) {
      setStatus("Error", "err");
      renderErrorAlert(err.message || String(err));
    }
  }

  function applyPhotoResponse(data) {
    state.sessionId = data.session_id;
    state.fen = data.fen;
    state.pieces = data.pieces || {};
    state.sure = data.sure;
    state.check = data.check;
    state.analysis = data.analysis;
    state.cornersDirty = false;
    state.imageWidth = data.image_width || state.imageWidth;
    state.imageHeight = data.image_height || state.imageHeight;
    state.timing = `Vision ${data.vision_seconds}s · Total ${data.total_seconds}s`;

    if (data.corners) {
      state.corners = data.corners.map(([x, y]) => [x, y]);
      cornersSub.textContent = "Drag any dot if a corner is slightly off, then tap Apply.";
    } else {
      // Fallback centered box so the user can drag corners onto the board
      state.corners = [
        [0.2, 0.2],
        [0.8, 0.2],
        [0.8, 0.8],
        [0.2, 0.8],
      ];
      state.cornersDirty = true;
      cornersSub.textContent = "Board not found automatically — drag the 4 dots onto the board corners and tap Apply.";
    }

    emptyState.hidden = true;
    cornersSection.hidden = false;
    boardSection.hidden = !data.found;
    flipBtn.disabled = !data.found;
    applyCornersBtn.disabled = !state.cornersDirty;

    photoPreview.src = state.photoUrl;
    renderAll();
  }

  async function recheckFen() {
    if (!state.fen) return;
    setStatus("Thinking…", "busy");
    try {
      const resp = await fetchWithRetry("/api/analyze_fen", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fen: state.fen, turn: state.turn }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Server error");
      state.fen = data.fen;
      state.pieces = data.pieces;
      state.check = data.check;
      state.analysis = data.analysis;
      state.timing = `Stockfish ${data.total_seconds}s`;
      renderAll();
      setStatus("Ready", "ok");
    } catch (err) {
      setStatus("Error", "err");
      renderErrorAlert(err.message || String(err));
    }
  }

  async function applyAdjustedCorners() {
    if (!state.sessionId || !state.corners || state.busy) return;
    closePicker();
    alertsEl.hidden = true;
    applyCornersBtn.disabled = true;
    setStatus("Re-reading…", "busy");
    try {
      const resp = await fetchWithRetry("/api/recheck_corners", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.sessionId,
          corners: state.corners,
          turn: state.turn,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Could not apply corners");
      applyPhotoResponse(data);
      setStatus("Ready", "ok");
    } catch (err) {
      applyCornersBtn.disabled = false;
      setStatus("Error", "err");
      renderErrorAlert(err.message || String(err));
    }
  }

  function renderErrorAlert(message) {
    alertsEl.hidden = false;
    alertsEl.innerHTML = `<div class="alert error"><strong>Error</strong>${escapeHtml(message)}</div>`;
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function renderAlerts() {
    const items = [];
    if (!state.fen && state.sessionId) {
      items.push({
        cls: "alert error",
        title: "No board found",
        body: "Drag the 4 dots onto the board corners below and tap Apply corners.",
      });
    }
    if (state.fen && !state.sure) {
      items.push({
        cls: "alert",
        title: "Not sure which side is White",
        body: "Check the 2D board below. If White is at the top, tap Flip a1/h8.",
      });
    }
    if (state.check) {
      for (const e of state.check.errors || []) {
        items.push({ cls: "alert error", title: "Position error (Stockfish paused)", body: e });
      }
      for (const w of state.check.warnings || []) {
        items.push({ cls: "alert", title: "Check this square", body: w });
      }
    }
    if (state.analysis && !state.analysis.ok && state.analysis.error) {
      items.push({ cls: "alert error", title: "Stockfish", body: state.analysis.error });
    }

    if (items.length === 0) {
      alertsEl.hidden = true;
      alertsEl.innerHTML = "";
    } else {
      alertsEl.hidden = false;
      alertsEl.innerHTML = items
        .map((it) => `<div class="${it.cls}"><strong>${escapeHtml(it.title)}</strong>${escapeHtml(it.body)}</div>`)
        .join("");
    }
  }

  function evalToWhitePercent(ans) {
    if (!ans || !ans.ok) return 50;
    if (ans.mate !== null && ans.mate !== undefined) {
      return ans.mate > 0 ? 98 : 2;
    }
    if (ans.eval_cp === null || ans.eval_cp === undefined) return 50;
    const pct = 50 + 45 * Math.tanh(ans.eval_cp / 400);
    return Math.max(4, Math.min(96, pct));
  }

  function renderMoveAndEval() {
    const side = state.turn === "w" ? "White" : "Black";
    moveLabel.textContent = `Best move (${side})`;
    const ans = state.analysis;

    if (ans && ans.ok && ans.best_move_san) {
      moveValue.innerHTML = `${escapeHtml(ans.best_move_san)}<span class="move-sub">${escapeHtml(ans.from_sq)} → ${escapeHtml(ans.to_sq)}</span>`;
      const text = ans.eval_text || "0.0";
      evalBadge.textContent = text;
      evalBarText.textContent = text;
      const whiteUp = (ans.mate !== null && ans.mate > 0) || (ans.eval_cp !== null && ans.eval_cp >= 0);
      evalBadge.className = "eval-badge" + (whiteUp ? " white-up" : "");
      evalFillWhite.style.height = `${evalToWhitePercent(ans).toFixed(1)}%`;
    } else {
      moveValue.textContent = "—";
      evalBadge.textContent = "—";
      evalBadge.className = "eval-badge";
      evalBarText.textContent = "";
      evalFillWhite.style.height = "50%";
    }

    if (state.fen) {
      const fullFen = `${state.fen} ${state.turn} - - 0 1`;
      fenText.textContent = fullFen;
      lichessLink.href = `https://lichess.org/editor/${state.fen}_${state.turn}_-_-_0_1`;
    }
    timingLine.textContent = state.timing;
  }

  function renderBoard() {
    if (!state.fen) return;
    const problemSquares = new Set((state.check && state.check.squares) || []);
    const hasErrors = Boolean(state.check && state.check.errors && state.check.errors.length > 0);
    const ans = state.analysis && state.analysis.ok ? state.analysis : null;
    const fromSq = ans ? ans.from_sq : null;
    const toSq = ans ? ans.to_sq : null;

    const parts = [];

    // Arrow marker definition
    parts.push(`
      <defs>
        <marker id="moveArrowHead" markerWidth="4.2" markerHeight="4.2" refX="2.7" refY="2.1" orient="auto">
          <path d="M0,0 L4.2,2.1 L0,4.2 z" fill="rgba(255, 90, 31, 0.9)" />
        </marker>
      </defs>
    `);

    // 64 squares
    for (let row = 0; row < 8; row++) {
      for (let col = 0; col < 8; col++) {
        const sq = FILES[col] + (8 - row);
        const x = col * 100;
        const y = row * 100;
        const isLight = (row + col) % 2 === 0;
        let fill = isLight ? "#e4e7ea" : "#8e97a0";
        if (sq === fromSq || sq === toSq) {
          fill = isLight ? "#ffe3c2" : "#d99d66";
        }
        parts.push(`<rect data-sq="${sq}" x="${x}" y="${y}" width="100" height="100" fill="${fill}" />`);

        if (problemSquares.has(sq)) {
          const stroke = hasErrors ? "#d93838" : "#e5a000";
          parts.push(`<rect x="${x + 4}" y="${y + 4}" width="92" height="92" fill="none" stroke="${stroke}" stroke-width="8" pointer-events="none"/>`);
        }

        if (state.selectedSquare === sq) {
          parts.push(`<rect x="${x + 4}" y="${y + 4}" width="92" height="92" fill="none" stroke="#ff5a1f" stroke-width="8" pointer-events="none"/>`);
        }

        // Rank & file labels
        const labelColor = isLight ? "#5b636b" : "#f1f3f5";
        if (col === 0) {
          parts.push(`<text x="${x + 7}" y="${y + 22}" font-size="18" font-weight="700" fill="${labelColor}" pointer-events="none">${8 - row}</text>`);
        }
        if (row === 7) {
          parts.push(`<text x="${x + 83}" y="${y + 92}" font-size="18" font-weight="700" fill="${labelColor}" pointer-events="none">${FILES[col]}</text>`);
        }

        // Piece icon
        const piece = state.pieces[sq];
        if (piece) {
          parts.push(`
            <g transform="translate(${x + 5}, ${y + 5}) scale(2)" pointer-events="none">
              ${pieceSvgMarkup(piece)}
            </g>
          `);
        }
      }
    }

    // Best-move arrow on top
    if (fromSq && toSq) {
      const a = squareToXY(fromSq);
      const b = squareToXY(toSq);
      const x1 = a.x + 50;
      const y1 = a.y + 50;
      const x2 = b.x + 50;
      const y2 = b.y + 50;
      const dx = x2 - x1;
      const dy = y2 - y1;
      const dist = Math.hypot(dx, dy) || 1;
      const trimEnd = 22;
      const ex = x2 - (dx / dist) * trimEnd;
      const ey = y2 - (dy / dist) * trimEnd;
      parts.push(`
        <line x1="${x1}" y1="${y1}" x2="${ex}" y2="${ey}"
          stroke="rgba(255, 90, 31, 0.88)" stroke-width="15" stroke-linecap="round"
          marker-end="url(#moveArrowHead)" pointer-events="none" />
      `);
    }

    chessboardSvg.innerHTML = parts.join("");
  }

  // Draggable 4 corners overlay
  function renderCornersOverlay() {
    if (!state.corners || !state.imageWidth || !state.imageHeight) return;
    const vw = 1000;
    const vh = Math.round((state.imageHeight / state.imageWidth) * vw);
    cornersOverlay.setAttribute("viewBox", `0 0 ${vw} ${vh}`);

    const pts = state.corners.map(([nx, ny]) => [nx * vw, ny * vh]);
    const poly = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");

    const handles = pts
      .map(
        ([x, y], i) => `
      <g class="corner-handle" data-idx="${i}">
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="44" fill="transparent" />
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="20" fill="rgba(255, 90, 31, 0.92)" stroke="#ffffff" stroke-width="4" />
        <text x="${x.toFixed(1)}" y="${(y + 6).toFixed(1)}" text-anchor="middle" font-size="16" font-weight="700" fill="#ffffff" pointer-events="none">${CORNER_LABELS[i]}</text>
      </g>`
      )
      .join("");

    cornersOverlay.innerHTML = `
      <polygon points="${poly}" fill="rgba(255, 90, 31, 0.14)" stroke="#ff5a1f" stroke-width="5" pointer-events="none" />
      ${handles}
    `;
  }

  let dragIdx = null;
  cornersOverlay.addEventListener("pointerdown", (e) => {
    const handle = e.target.closest(".corner-handle");
    if (!handle) return;
    dragIdx = parseInt(handle.dataset.idx, 10);
    cornersOverlay.setPointerCapture(e.pointerId);
    e.preventDefault();
  });

  cornersOverlay.addEventListener("pointermove", (e) => {
    if (dragIdx === null || !state.corners) return;
    const rect = cornersOverlay.getBoundingClientRect();
    const nx = Math.max(0.01, Math.min(0.99, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0.01, Math.min(0.99, (e.clientY - rect.top) / rect.height));
    state.corners[dragIdx] = [nx, ny];
    state.cornersDirty = true;
    applyCornersBtn.disabled = false;
    renderCornersOverlay();
  });

  function stopDrag(e) {
    if (dragIdx !== null) {
      dragIdx = null;
      try {
        cornersOverlay.releasePointerCapture(e.pointerId);
      } catch (_) {}
    }
  }
  cornersOverlay.addEventListener("pointerup", stopDrag);
  cornersOverlay.addEventListener("pointercancel", stopDrag);

  // Tap-to-edit square on 2D board
  function openPicker(sq) {
    state.selectedSquare = sq;
    pickerTitle.textContent = `Edit ${sq}`;
    const current = state.pieces[sq] || "";
    const choices = ["K", "Q", "R", "B", "N", "P", "", "k", "q", "r", "b", "n", "p"];
    pickerGrid.innerHTML = choices
      .map((p) => {
        const sel = p === current ? " selected" : "";
        if (!p) {
          return `<button type="button" class="pick-btn clear-btn${sel}" data-piece="">Empty</button>`;
        }
        return `<button type="button" class="pick-btn${sel}" data-piece="${p}" aria-label="${p}">
          <svg viewBox="0 0 45 45">${pieceSvgMarkup(p)}</svg>
        </button>`;
      })
      .join("");
    piecePicker.hidden = false;
    renderBoard();
  }

  function closePicker() {
    state.selectedSquare = null;
    piecePicker.hidden = true;
    if (state.fen) renderBoard();
  }

  chessboardSvg.addEventListener("click", (e) => {
    const rect = e.target.closest("rect[data-sq]");
    if (!rect || state.busy) return;
    const sq = rect.dataset.sq;
    if (state.selectedSquare === sq) {
      closePicker();
    } else {
      openPicker(sq);
    }
  });

  pickerGrid.addEventListener("click", (e) => {
    const btn = e.target.closest(".pick-btn");
    if (!btn || !state.selectedSquare) return;
    const piece = btn.dataset.piece;
    const sq = state.selectedSquare;
    if (piece) {
      state.pieces[sq] = piece;
    } else {
      delete state.pieces[sq];
    }
    state.fen = piecesToFen(state.pieces);
    closePicker();
    recheckFen();
  });

  pickerClose.addEventListener("click", closePicker);

  function renderAll() {
    renderAlerts();
    renderMoveAndEval();
    renderBoard();
    renderCornersOverlay();
  }

  // Event listeners
  cameraInput.addEventListener("change", (e) => {
    handlePhotoSelected(e.target.files[0]);
    e.target.value = "";
  });

  galleryInput.addEventListener("change", (e) => {
    handlePhotoSelected(e.target.files[0]);
    e.target.value = "";
  });

  function setTurn(t) {
    if (state.turn === t) return;
    state.turn = t;
    turnWhite.classList.toggle("active", t === "w");
    turnBlack.classList.toggle("active", t === "b");
    if (state.mode === "live" && state.liveId) {
      sendLiveAction("turn", t);
    } else if (state.fen) {
      recheckFen();
    }
  }

  turnWhite.addEventListener("click", () => setTurn("w"));
  turnBlack.addEventListener("click", () => setTurn("b"));

  flipBtn.addEventListener("click", () => {
    if (state.mode === "live") {
      if (!state.liveId) return;
      closePicker();
      sendLiveAction("flip");
      return;
    }
    if (!state.fen || state.busy) return;
    closePicker();
    state.pieces = flipPieces(state.pieces);
    state.fen = piecesToFen(state.pieces);
    state.sure = true;
    if (state.corners && state.corners.length === 4) {
      state.corners = [state.corners[2], state.corners[3], state.corners[0], state.corners[1]];
    }
    renderCornersOverlay();
    recheckFen();
  });

  // --- Step 6: Live mode (camera, 3-frame lock, projected arrow, hints) ---
  function syncTurnButtons(turn) {
    state.turn = turn;
    turnWhite.classList.toggle("active", turn === "w");
    turnBlack.classList.toggle("active", turn === "b");
  }

  function updateFlipButtonLabel() {
    if (state.mode === "live" && state.liveUserFlipped) {
      flipBtn.textContent = "↻ Flipped ✓";
    } else {
      flipBtn.textContent = "↻ Flip a1/h8";
    }
  }

  function setMode(mode) {
    if (state.mode === mode) return;
    if (mode !== "live") stopLiveCamera();
    state.mode = mode;
    modePhoto.classList.toggle("active", mode === "photo");
    modeLive.classList.toggle("active", mode === "live");
    modePhoto.setAttribute("aria-selected", String(mode === "photo"));
    modeLive.setAttribute("aria-selected", String(mode === "live"));

    photoControls.hidden = mode !== "photo";
    liveControls.hidden = mode !== "live";
    liveSection.hidden = mode !== "live";
    cornersSection.hidden = mode !== "photo" || !state.sessionId;
    emptyState.hidden = mode === "live" || Boolean(state.sessionId);
    flipBtn.disabled = mode === "live" ? !state.liveId : !state.fen;
    updateFlipButtonLabel();
  }

  modePhoto.addEventListener("click", () => setMode("photo"));
  modeLive.addEventListener("click", () => setMode("live"));

  function renderLiveOverlay(corners, arrow, width, height) {
    if (!width || !height) {
      liveOverlay.innerHTML = "";
      return;
    }
    const vw = 1000;
    const vh = Math.round((height / width) * vw);
    liveOverlay.setAttribute("viewBox", `0 0 ${vw} ${vh}`);
    const parts = [
      `<defs>
        <marker id="liveArrowHead" markerWidth="4.2" markerHeight="4.2" refX="2.7" refY="2.1" orient="auto">
          <path d="M0,0 L4.2,2.1 L0,4.2 z" fill="#ff5a1f" />
        </marker>
      </defs>`,
    ];

    if (corners && corners.length === 4) {
      const poly = corners.map(([nx, ny]) => `${(nx * vw).toFixed(1)},${(ny * vh).toFixed(1)}`).join(" ");
      parts.push(`<polygon points="${poly}" fill="rgba(54, 201, 108, 0.08)" stroke="#36c96c" stroke-width="5" />`);
    }

    if (arrow && arrow.from && arrow.to) {
      const x1 = arrow.from[0] * vw;
      const y1 = arrow.from[1] * vh;
      const x2 = arrow.to[0] * vw;
      const y2 = arrow.to[1] * vh;
      parts.push(`<circle cx="${x1.toFixed(1)}" cy="${y1.toFixed(1)}" r="12" fill="rgba(255, 90, 31, 0.9)" stroke="#ffffff" stroke-width="3" />`);
      parts.push(`<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="rgba(23,25,28,0.65)" stroke-width="22" stroke-linecap="round" />`);
      parts.push(`<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#ff5a1f" stroke-width="14" stroke-linecap="round" marker-end="url(#liveArrowHead)" />`);
    }

    liveOverlay.innerHTML = parts.join("");
  }

  function applyLiveFrameResponse(data) {
    state.liveId = data.live_id;
    state.liveUserFlipped = Boolean(data.user_flipped);
    syncTurnButtons(data.turn || state.turn);
    flipBtn.disabled = false;
    updateFlipButtonLabel();

    liveHint.textContent = data.hint || "";
    liveHint.className = "live-hint" + (
      data.status === "locked" ? " locked" :
      data.status === "locking" ? " locking" :
      data.status === "blurry" || data.status === "no_board" || data.status === "invalid" ? " warn" : ""
    );

    const engTag = data.engine_ran ? " · Stockfish updated" : "";
    liveMeta.textContent = `Sharpness ${data.sharpness} · Frame ${data.total_seconds}s${engTag}`;
    renderLiveOverlay(data.corners, data.arrow, data.image_width, data.image_height);

    if (data.fen) {
      state.fen = data.fen;
      state.pieces = data.pieces || {};
      state.sure = data.sure;
      state.check = data.check;
      state.analysis = data.analysis;
      state.timing = `Live · ${data.total_seconds}s`;
      boardSection.hidden = false;
      renderAlerts();
      renderMoveAndEval();
      renderBoard();
    }
  }

  async function sendLiveBlob(blob) {
    const form = new FormData();
    form.append("file", blob, "frame.jpg");
    if (state.liveId) form.append("live_id", state.liveId);
    form.append("turn", state.turn);

    const resp = await fetch("/api/live/frame", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Live frame error");
    applyLiveFrameResponse(data);
  }

  async function sendLiveAction(action, turnVal) {
    if (!state.liveId) return;
    setStatus("Updating…", "busy");
    try {
      const resp = await fetch("/api/live/action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          live_id: state.liveId,
          action,
          turn: turnVal || state.turn,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Live action error");
      state.liveUserFlipped = Boolean(data.user_flipped);
      syncTurnButtons(data.turn || state.turn);
      updateFlipButtonLabel();
      liveHint.textContent = data.hint || "";

      if (action === "reset") {
        state.fen = null;
        state.pieces = {};
        state.analysis = null;
        state.check = null;
        boardSection.hidden = true;
        liveOverlay.innerHTML = "";
        liveHint.className = "live-hint";
        alertsEl.hidden = true;
      } else if (data.fen) {
        state.fen = data.fen;
        state.pieces = data.pieces || {};
        state.sure = data.sure;
        state.check = data.check;
        state.analysis = data.analysis;
        renderAlerts();
        renderMoveAndEval();
        renderBoard();
      }
      setStatus(state.liveRunning ? "Live" : "Ready", "ok");
    } catch (err) {
      setStatus("Error", "err");
      renderErrorAlert(err.message || String(err));
    }
  }

  function grabVideoFrameBlob() {
    return new Promise((resolve) => {
      const vw = liveVideo.videoWidth;
      const vh = liveVideo.videoHeight;
      if (!vw || !vh) return resolve(null);
      const scale = Math.min(1, MAX_LIVE_SIDE / Math.max(vw, vh));
      const w = Math.max(1, Math.round(vw * scale));
      const h = Math.max(1, Math.round(vh * scale));
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      canvas.getContext("2d").drawImage(liveVideo, 0, 0, w, h);
      canvas.toBlob((blob) => resolve(blob), "image/jpeg", 0.88);
    });
  }

  async function liveLoopStep() {
    if (!state.liveRunning) return;
    try {
      const blob = await grabVideoFrameBlob();
      if (blob && state.liveRunning) {
        await sendLiveBlob(blob);
      }
    } catch (err) {
      liveHint.textContent = err.message || "Frame error";
      liveHint.className = "live-hint warn";
    }
    if (state.liveRunning) {
      state.liveTimer = setTimeout(liveLoopStep, LIVE_FRAME_GAP_MS);
    }
  }

  async function startLiveCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      renderErrorAlert(
        "Live camera needs HTTPS on a phone. Start the laptop server with --https and open https://<laptop-IP>:8000."
      );
      return;
    }
    try {
      setStatus("Starting camera…", "busy");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      state.liveStream = stream;
      liveSimImg.hidden = true;
      liveVideo.hidden = false;
      liveVideo.srcObject = stream;
      await liveVideo.play();
      state.liveRunning = true;
      startLiveBtn.textContent = "⏹ Stop Camera";
      liveHint.textContent = "Point at the chessboard…";
      liveHint.className = "live-hint";
      setStatus("Live", "ok");
      liveLoopStep();
    } catch (err) {
      setStatus("Error", "err");
      renderErrorAlert(`Could not open camera: ${err.message || err}`);
    }
  }

  function stopLiveCamera() {
    state.liveRunning = false;
    if (state.liveTimer) {
      clearTimeout(state.liveTimer);
      state.liveTimer = null;
    }
    if (state.liveStream) {
      for (const track of state.liveStream.getTracks()) track.stop();
      state.liveStream = null;
    }
    liveVideo.srcObject = null;
    startLiveBtn.textContent = "▶ Start Camera";
    if (state.mode === "live") setStatus("Ready", "ok");
  }

  startLiveBtn.addEventListener("click", () => {
    if (state.liveRunning) stopLiveCamera();
    else startLiveCamera();
  });

  resetLiveBtn.addEventListener("click", () => {
    if (state.liveId) {
      sendLiveAction("reset");
    } else {
      liveOverlay.innerHTML = "";
      liveHint.textContent = "Tap Start Camera (or Test with saved photo)";
      liveHint.className = "live-hint";
    }
  });

  // Manual testing without pieces: feed a saved photo into the exact Live pipeline
  simFrameInput.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    stopLiveCamera();
    setStatus("Testing frame…", "busy");
    try {
      const { blob, width, height } = await shrinkPhoto(file);
      if (state.liveSimUrl) URL.revokeObjectURL(state.liveSimUrl);
      state.liveSimBlob = blob;
      state.liveSimUrl = URL.createObjectURL(blob);
      state.liveSimW = width;
      state.liveSimH = height;
      liveVideo.hidden = true;
      liveSimImg.hidden = false;
      liveSimImg.src = state.liveSimUrl;
      simRepeatBtn.disabled = false;
      await sendLiveBlob(blob);
      setStatus("Ready", "ok");
    } catch (err) {
      setStatus("Error", "err");
      renderErrorAlert(err.message || String(err));
    }
  });

  simRepeatBtn.addEventListener("click", async () => {
    if (!state.liveSimBlob || state.busy) return;
    setStatus("Testing frame…", "busy");
    try {
      await sendLiveBlob(state.liveSimBlob);
      setStatus("Ready", "ok");
    } catch (err) {
      setStatus("Error", "err");
      renderErrorAlert(err.message || String(err));
    }
  });

  applyCornersBtn.addEventListener("click", applyAdjustedCorners);

  copyFenBtn.addEventListener("click", async () => {
    if (!state.fen) return;
    const full = `${state.fen} ${state.turn} - - 0 1`;
    let copied = false;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(full);
        copied = true;
      }
    } catch (_) {}
    if (!copied) {
      const ta = document.createElement("textarea");
      ta.value = full;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {
        copied = document.execCommand("copy");
      } catch (_) {}
      document.body.removeChild(ta);
    }
    copyFenBtn.textContent = copied ? "Copied!" : "Select text above";
    setTimeout(() => {
      copyFenBtn.textContent = "Copy FEN";
    }, 1200);
  });
})();
