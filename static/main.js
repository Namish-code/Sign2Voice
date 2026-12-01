document.addEventListener("DOMContentLoaded", async () => {
  const video = document.getElementById("webcam");
  const videoWrapper = document.getElementById("video-wrapper");
  const predictionCard = document.getElementById("prediction-card");
  const canvas = document.getElementById("capture-canvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const skeletonCanvas = document.getElementById("skeleton-canvas");
  const sCtx = skeletonCanvas.getContext("2d");

  const predictedWordEl = document.getElementById("predicted-word");
  const liveReasonEl = document.getElementById("live-reason");
  const confidenceValueEl = document.getElementById("confidence-value");
  const confidenceFillEl = document.getElementById("confidence-fill");
  const holdValueEl = document.getElementById("hold-value");
  const holdFillEl = document.getElementById("hold-fill");
  const top3El = document.getElementById("top3-candidates");
  const sentenceBufferEl = document.getElementById("sentence-buffer");
  const lightWarningEl = document.getElementById("light-warning");
  const connectionStatusEl = document.getElementById("connection-status");
  const fpsCounterEl = document.getElementById("fps-counter");
  const latencyCounterEl = document.getElementById("latency-counter");
  const modeBadgeEl = document.getElementById("model-mode-badge");
  const cameraOverlayEl = document.getElementById("camera-overlay");
  const commitToastEl = document.getElementById("commit-toast");

  const pauseCamBtn = document.getElementById("pause-cam-btn");
  const muteBtn = document.getElementById("mute-btn");
  const speakSentenceBtn = document.getElementById("speak-sentence-btn");
  const undoBtn = document.getElementById("undo-btn");
  const copyBtn = document.getElementById("copy-btn");
  const clearBtn = document.getElementById("clear-btn");

  const guideSearchEl = document.getElementById("guide-search");
  const guideMatchCountEl = document.getElementById("guide-match-count");
  const guideSelectEl = document.getElementById("guide-select");
  const guideCanvas = document.getElementById("guide-canvas");
  const gCtx = guideCanvas.getContext("2d");
  const guideScrubberEl = document.getElementById("guide-scrubber");
  const guideFrameLabelEl = document.getElementById("guide-frame-label");
  const guideSummaryEl = document.getElementById("guide-summary");
  const guideHintEl = document.getElementById("guide-hint");
  const guidePrevBtn = document.getElementById("guide-prev-btn");
  const guidePlayBtn = document.getElementById("guide-play-btn");
  const guideStepBtn = document.getElementById("guide-step-btn");
  const guideSpeedBtn = document.getElementById("guide-speed-btn");
  const guideTrimBtn = document.getElementById("guide-trim-btn");
  const guideVideoLinkEl = document.getElementById("guide-video-link");
  const guideIslrtcLinkEl = document.getElementById("guide-islrtc-link");

  const runtimeCfg = {
    targetFps: 30,
    captureWidth: 480,
    captureHeight: 360,
    jpegQuality: 0.75,
    ackTimeoutMs: 800,
    luxThreshold: 55,
  };

  try {
    const resp = await fetch("/config");
    if (resp.ok) {
      const cfg = await resp.json();
      if (cfg.client) {
        runtimeCfg.targetFps = cfg.client.target_fps ?? runtimeCfg.targetFps;
        runtimeCfg.captureWidth = cfg.client.capture_width ?? runtimeCfg.captureWidth;
        runtimeCfg.captureHeight = cfg.client.capture_height ?? runtimeCfg.captureHeight;
        runtimeCfg.jpegQuality = cfg.client.jpeg_quality ?? runtimeCfg.jpegQuality;
        runtimeCfg.ackTimeoutMs = cfg.client.ack_timeout_ms ?? runtimeCfg.ackTimeoutMs;
        runtimeCfg.luxThreshold = cfg.client.low_light_luma_threshold ?? runtimeCfg.luxThreshold;
      }
      if (cfg.mode) {
        modeBadgeEl.textContent = `${cfg.mode.toUpperCase()} (${cfg.num_classes} classes)`;
      }
    }
  } catch (err) {
    console.warn("Could not load /config, using defaults:", err);
  }

  canvas.width = runtimeCfg.captureWidth;
  canvas.height = runtimeCfg.captureHeight;

  const frameInterval = 1000 / runtimeCfg.targetFps;
  let lastFrameTime = 0;
  let frameCount = 0;
  let lastFpsUpdate = Date.now();
  let awaitingAck = false;
  let lastEmitTime = 0;
  let cameraPaused = false;
  let voiceMuted = false;
  let toastTimer = null;

  const socket = io();

  socket.on("connect", () => {
    connectionStatusEl.textContent = "Connected";
    connectionStatusEl.style.color = "#4ade80";
    awaitingAck = false;
  });

  socket.on("disconnect", () => {
    connectionStatusEl.textContent = "Disconnected";
    connectionStatusEl.style.color = "#f87171";
    awaitingAck = false;
  });

  socket.on("server_info", (info) => {
    if (info && info.mode) {
      modeBadgeEl.textContent = `${info.mode.toUpperCase()} (${info.num_classes} classes)`;
    }
  });

  socket.on("frame_processed", (ack) => {
    awaitingAck = false;
    if (ack && typeof ack.latency_ms === "number") {
      latencyCounterEl.textContent = `${ack.latency_ms.toFixed(0)} ms`;
    }
  });

  function triggerCommitFlash(word) {
    videoWrapper.classList.add("committed-flash");
    predictionCard.classList.add("committed-flash");
    commitToastEl.textContent = `Committed: ${word}`;
    commitToastEl.classList.remove("hidden");

    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      videoWrapper.classList.remove("committed-flash");
      predictionCard.classList.remove("committed-flash");
      commitToastEl.classList.add("hidden");
    }, 900);
  }

  socket.on("gesture_prediction", (data) => {
    const { text, confidence, sentence } = data;
    predictedWordEl.textContent = text;
    const confidencePct = Math.round((confidence || 0) * 100);
    confidenceValueEl.textContent = `${confidencePct}%`;
    confidenceFillEl.style.width = `${confidencePct}%`;

    if (sentence !== undefined) {
      sentenceBufferEl.textContent = sentence;
    }

    if (text && text !== "NEUTRAL") {
      triggerCommitFlash(text);
      speakText(text);
    }
  });

  socket.on("gesture_preview", (data) => {
    const { text, confidence, hold_progress, top3, latency_ms, reason } = data;
    predictedWordEl.textContent = text || "NEUTRAL";
    if (reason) liveReasonEl.textContent = reason.replaceAll("_", " ");

    const confPct = Math.round((confidence || 0) * 100);
    const holdPct = Math.round((hold_progress || 0) * 100);

    confidenceValueEl.textContent = `${confPct}%`;
    confidenceFillEl.style.width = `${confPct}%`;
    holdValueEl.textContent = `${holdPct}%`;
    holdFillEl.style.width = `${holdPct}%`;

    if (typeof latency_ms === "number") {
      latencyCounterEl.textContent = `${latency_ms.toFixed(0)} ms`;
    }

    if (Array.isArray(top3)) {
      top3El.innerHTML = top3
        .map((item) => `<span class="top3-pill">${item.label}: ${Math.round(item.confidence * 100)}%</span>`)
        .join("");
    }
  });

  socket.on("sentence_update", (data) => {
    if (data && data.sentence !== undefined) {
      sentenceBufferEl.textContent = data.sentence;
    }
  });

  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [0, 9], [9, 10], [10, 11], [11, 12],
    [0, 13], [13, 14], [14, 15], [15, 16],
    [0, 17], [17, 18], [18, 19], [19, 20],
    [5, 9], [9, 13], [13, 17], [0, 17]
  ];
  const POSE_CONNECTIONS = [[1, 2], [1, 3], [2, 4]];

  function renderSkeleton(targetCtx, w, h, data, pointScale = 1.0, mapFn = null, clearBg = true) {
    if (clearBg) targetCtx.clearRect(0, 0, w, h);
    if (!data) return;

    const toScreen = mapFn || ((pt) => [(1 - pt[0]) * w, pt[1] * h]);

    if (data.pose && data.pose.length === 5) {
      const nose = data.pose[0];
      const lSh = data.pose[1];
      const rSh = data.pose[2];
      if (nose && lSh && rSh) {
        const [nx, ny] = toScreen(nose);
        const [lx, ly] = toScreen(lSh);
        const [rx, ry] = toScreen(rSh);
        const shSpan = Math.max(18, Math.hypot(lx - rx, ly - ry));
        const headR = Math.max(10, shSpan * 0.27);
        const shMidX = (lx + rx) / 2;
        const shMidY = (ly + ry) / 2;

        // Subtle chest/torso trapezoid so chest vs waist vs shoulder height is clear
        const torsoBotY = shMidY + shSpan * 1.15;
        targetCtx.beginPath();
        targetCtx.moveTo(lx, ly);
        targetCtx.lineTo(rx, ry);
        targetCtx.lineTo(rx + (shMidX - rx) * 0.22, torsoBotY);
        targetCtx.lineTo(lx + (shMidX - lx) * 0.22, torsoBotY);
        targetCtx.closePath();
        targetCtx.fillStyle = "rgba(34, 197, 94, 0.08)";
        targetCtx.strokeStyle = "rgba(74, 222, 128, 0.22)";
        targetCtx.lineWidth = 1.2;
        targetCtx.fill();
        targetCtx.stroke();

        // Neck line
        targetCtx.beginPath();
        targetCtx.moveTo(shMidX, shMidY);
        targetCtx.lineTo(nx, ny + headR * 0.65);
        targetCtx.strokeStyle = "rgba(74, 222, 128, 0.45)";
        targetCtx.lineWidth = 2.5 * pointScale;
        targetCtx.stroke();

        // Head oval + eyes/mouth cues so chin vs forehead touch is obvious
        targetCtx.beginPath();
        targetCtx.ellipse(nx, ny - headR * 0.05, headR * 0.85, headR * 1.05, 0, 0, 2 * Math.PI);
        targetCtx.fillStyle = "rgba(148, 163, 184, 0.16)";
        targetCtx.strokeStyle = "rgba(203, 213, 225, 0.45)";
        targetCtx.lineWidth = 1.5;
        targetCtx.fill();
        targetCtx.stroke();

        targetCtx.fillStyle = "rgba(226, 232, 240, 0.55)";
        targetCtx.beginPath();
        targetCtx.arc(nx - headR * 0.30, ny - headR * 0.28, 1.7, 0, 2 * Math.PI);
        targetCtx.arc(nx + headR * 0.30, ny - headR * 0.28, 1.7, 0, 2 * Math.PI);
        targetCtx.fill();
        targetCtx.beginPath();
        targetCtx.arc(nx, ny + headR * 0.35, headR * 0.28, 0.15 * Math.PI, 0.85 * Math.PI);
        targetCtx.strokeStyle = "rgba(226, 232, 240, 0.45)";
        targetCtx.lineWidth = 1.3;
        targetCtx.stroke();
      }

      targetCtx.strokeStyle = "#22c55e";
      targetCtx.lineWidth = 3 * pointScale;
      POSE_CONNECTIONS.forEach(([i, j]) => {
        const p1 = data.pose[i];
        const p2 = data.pose[j];
        if (p1 && p2) {
          const [x1, y1] = toScreen(p1);
          const [x2, y2] = toScreen(p2);
          targetCtx.beginPath();
          targetCtx.moveTo(x1, y1);
          targetCtx.lineTo(x2, y2);
          targetCtx.stroke();
        }
      });

      // Connect elbows -> wrists so hands do not float disconnected
      const forearmPairs = [
        [data.pose[3], data.left_hand && data.left_hand[0], "#38bdf8"],
        [data.pose[4], data.right_hand && data.right_hand[0], "#ec4899"],
      ];
      forearmPairs.forEach(([elbow, wrist, col]) => {
        if (elbow && wrist) {
          const [x1, y1] = toScreen(elbow);
          const [x2, y2] = toScreen(wrist);
          targetCtx.strokeStyle = col;
          targetCtx.lineWidth = 2.6 * pointScale;
          targetCtx.beginPath();
          targetCtx.moveTo(x1, y1);
          targetCtx.lineTo(x2, y2);
          targetCtx.stroke();
        }
      });

      data.pose.forEach((pt, idx) => {
        if (!pt || pt.length < 2) return;
        const [x, y] = toScreen(pt);
        targetCtx.beginPath();
        targetCtx.arc(x, y, (idx === 0 ? 3.5 : 5.5) * pointScale, 0, 2 * Math.PI);
        targetCtx.fillStyle = idx === 0 ? "#facc15" : "#4ade80";
        targetCtx.fill();
      });
    }

    function drawHand(landmarks, color) {
      if (!landmarks || landmarks.length === 0) return;
      targetCtx.strokeStyle = color;
      targetCtx.lineWidth = 2.5 * pointScale;
      HAND_CONNECTIONS.forEach(([i, j]) => {
        const p1 = landmarks[i];
        const p2 = landmarks[j];
        if (p1 && p2) {
          const [x1, y1] = toScreen(p1);
          const [x2, y2] = toScreen(p2);
          targetCtx.beginPath();
          targetCtx.moveTo(x1, y1);
          targetCtx.lineTo(x2, y2);
          targetCtx.stroke();
        }
      });
      landmarks.forEach((pt) => {
        if (!pt) return;
        const [x, y] = toScreen(pt);
        targetCtx.beginPath();
        targetCtx.arc(x, y, 3.2 * pointScale, 0, 2 * Math.PI);
        targetCtx.fillStyle = "#ffffff";
        targetCtx.fill();
      });
    }

    drawHand(data.left_hand, "#38bdf8");
    drawHand(data.right_hand, "#ec4899");
  }

  socket.on("landmarks", (data) => {
    if (!video.videoWidth || !video.videoHeight) return;
    if (skeletonCanvas.width !== video.videoWidth || skeletonCanvas.height !== video.videoHeight) {
      skeletonCanvas.width = video.videoWidth;
      skeletonCanvas.height = video.videoHeight;
    }
    renderSkeleton(sCtx, skeletonCanvas.width, skeletonCanvas.height, data, 1.0);
  });

  // Sign Guide reference tutor (active-stroke crop + body/forearms + 3x hand close-ups + scrubber)
  let signRefs = {};
  let guideTimer = null;
  let guideFramesActive = [];
  let guideFrameIdx = 0;
  let guidePlaying = true;
  const GUIDE_SPEEDS = [
    { label: "Speed: 0.5x", ms: 200 },
    { label: "Speed: 0.25x", ms: 380 },
    { label: "Speed: 1x", ms: 100 },
  ];
  let guideSpeedIdx = 0;
  let guideShowActiveOnly = true;
  let guideMapper = null;
  const BODY_PANEL_W = 282;

  function extractActiveGuideFrames(frames) {
    if (!frames || frames.length <= 6) return frames;
    // Detect frames where hands are visible AND moving or raised above resting waist y
    const handYs = frames.map((f) => {
      const ys = [];
      if (f.left_hand && f.left_hand.length > 0) ys.push(f.left_hand[0][1]);
      if (f.right_hand && f.right_hand.length > 0) ys.push(f.right_hand[0][1]);
      return ys.length ? Math.min(...ys) : null;
    });
    const validYs = handYs.filter((y) => y !== null);
    if (validYs.length < 5) return frames;

    const restY = Math.max(...validYs);
    const activeFlags = frames.map((f, idx) => {
      if (handYs[idx] === null) return false;
      if (restY - handYs[idx] >= 0.045) return true;
      if (idx > 0 && handYs[idx - 1] !== null) {
        const prev = frames[idx - 1];
        let step = 0;
        if (f.right_hand && f.right_hand.length && prev.right_hand && prev.right_hand.length) {
          step = Math.max(step, Math.hypot(f.right_hand[0][0] - prev.right_hand[0][0], f.right_hand[0][1] - prev.right_hand[0][1]));
        }
        if (f.left_hand && f.left_hand.length && prev.left_hand && prev.left_hand.length) {
          step = Math.max(step, Math.hypot(f.left_hand[0][0] - prev.left_hand[0][0], f.left_hand[0][1] - prev.left_hand[0][1]));
        }
        if (step >= 0.014) return true;
      }
      return false;
    });

    const first = activeFlags.indexOf(true);
    const last = activeFlags.lastIndexOf(true);
    if (first === -1 || last - first < 4) return frames;

    const s = Math.max(0, first - 1);
    const e = Math.min(frames.length, last + 2);
    return frames.slice(s, e);
  }

  function buildClipMapper(frames, w, h) {
    let minX = 1, maxX = 0, minY = 1, maxY = 0;
    let found = false;
    frames.forEach((f) => {
      [...(f.pose || []), ...(f.left_hand || []), ...(f.right_hand || [])].forEach((pt) => {
        if (!pt || pt.length < 2) return;
        const mx = 1 - pt[0];
        const my = pt[1];
        if (mx < minX) minX = mx;
        if (mx > maxX) maxX = mx;
        if (my < minY) minY = my;
        if (my > maxY) maxY = my;
        found = true;
      });
    });
    if (!found) return (pt) => [(1 - pt[0]) * w, pt[1] * h];

    const spanX = Math.max(0.18, maxX - minX);
    const spanY = Math.max(0.22, maxY - minY);
    const pad = 0.14;
    const scale = Math.min((w * (1 - 2 * pad)) / spanX, (h * (1 - 2 * pad)) / spanY);
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    return (pt) => [w / 2 + ((1 - pt[0]) - cx) * scale, h / 2 + (pt[1] - cy) * scale];
  }

  function classifyHandshape(handPts) {
    if (!handPts || handPts.length < 21) return "Not visible";
    const wrist = handPts[0];
    const fingerSpecs = [
      [5, 8],   // index
      [9, 12],  // middle
      [13, 16], // ring
      [17, 20], // pinky
    ];
    let extended = 0;
    fingerSpecs.forEach(([mcpIdx, tipIdx]) => {
      const mcpD = Math.hypot(handPts[mcpIdx][0] - wrist[0], handPts[mcpIdx][1] - wrist[1]);
      const tipD = Math.hypot(handPts[tipIdx][0] - wrist[0], handPts[tipIdx][1] - wrist[1]);
      if (tipD > mcpD * 1.32) extended++;
    });
    if (extended === 0) return "Closed / Fist";
    if (extended === 1) return "1-Finger Point";
    if (extended === 2) return "2 Fingers";
    return "Open Hand";
  }

  function describeHandHeight(handPt, posePts) {
    if (!handPt || !posePts || posePts.length < 3) return "mid-body";
    const y = handPt[1];
    const noseY = posePts[0][1];
    const shY = (posePts[1][1] + posePts[2][1]) / 2;
    if (y <= noseY + 0.05) return "face / head height";
    if (y <= shY + 0.04) return "chin / shoulder height";
    if (y <= shY + 0.16) return "chest height";
    return "waist / lower torso";
  }

  function describeSignMotion(frames) {
    let lhCount = 0, rhCount = 0;
    const activeFrames = frames.filter((f) => (f.left_hand && f.left_hand.length) || (f.right_hand && f.right_hand.length));
    frames.forEach((f) => {
      if (f.left_hand && f.left_hand.length > 0) lhCount++;
      if (f.right_hand && f.right_hand.length > 0) rhCount++;
    });
    const handsText =
      lhCount > 3 && rhCount > 3 ? "Both hands" :
      rhCount >= lhCount ? "Right hand (pink)" : "Left hand (blue)";

    const fStart = activeFrames[0] || frames[0];
    const fPeak = activeFrames[Math.floor(activeFrames.length / 2)] || fStart;
    const pickHand = (f) => (rhCount >= lhCount && f.right_hand && f.right_hand.length ? f.right_hand : (f.left_hand && f.left_hand.length ? f.left_hand : f.right_hand));

    const startH = pickHand(fStart);
    const peakH = pickHand(fPeak);
    const startZone = describeHandHeight(startH && startH[0], fStart.pose);
    const peakZone = describeHandHeight(peakH && peakH[0], fPeak.pose);
    const shape = classifyHandshape(peakH);

    return `${handsText} • ${startZone} → ${peakZone} (${shape})`;
  }

  function drawHandInset(handPts, boxX, boxY, boxW, boxH, color, title) {
    gCtx.save();
    gCtx.fillStyle = "rgba(15, 23, 42, 0.9)";
    gCtx.strokeStyle = color;
    gCtx.lineWidth = 1.2;
    gCtx.beginPath();
    gCtx.roundRect(boxX, boxY, boxW, boxH, 8);
    gCtx.fill();
    gCtx.stroke();

    const shapeLabel = classifyHandshape(handPts);
    gCtx.fillStyle = color;
    gCtx.font = "bold 10px Inter, sans-serif";
    gCtx.fillText(title, boxX + 8, boxY + 14);
    gCtx.fillStyle = "#cbd5e1";
    gCtx.font = "10px Inter, sans-serif";
    gCtx.fillText(shapeLabel, boxX + 8, boxY + boxH - 7);

    if (!handPts || handPts.length < 21) {
      gCtx.fillStyle = "#64748b";
      gCtx.font = "11px Inter, sans-serif";
      gCtx.fillText("Not used here", boxX + 36, boxY + boxH / 2 + 4);
      gCtx.restore();
      return;
    }

    // Center & zoom hand to fill ~68% of inset area
    let minX = 1, maxX = 0, minY = 1, maxY = 0;
    handPts.forEach((pt) => {
      const mx = 1 - pt[0];
      const my = pt[1];
      if (mx < minX) minX = mx;
      if (mx > maxX) maxX = mx;
      if (my < minY) minY = my;
      if (my > maxY) maxY = my;
    });
    const innerTop = boxY + 18;
    const innerH = boxH - 36;
    const innerW = boxW - 18;
    const span = Math.max(0.015, maxX - minX, maxY - minY);
    const scale = Math.min(innerW, innerH) * 0.78 / span;
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const mapHand = (pt) => [
      boxX + boxW / 2 + ((1 - pt[0]) - cx) * scale,
      innerTop + innerH / 2 + (pt[1] - cy) * scale,
    ];

    // Shaded palm polygon (wrist -> index_mcp -> middle -> ring -> pinky)
    const palmIdx = [0, 5, 9, 13, 17];
    gCtx.beginPath();
    palmIdx.forEach((idx, k) => {
      const [px, py] = mapHand(handPts[idx]);
      if (k === 0) gCtx.moveTo(px, py);
      else gCtx.lineTo(px, py);
    });
    gCtx.closePath();
    gCtx.fillStyle = color === "#ec4899" ? "rgba(236, 72, 153, 0.16)" : "rgba(56, 189, 248, 0.16)";
    gCtx.fill();

    // Draw finger bones
    HAND_CONNECTIONS.forEach(([i, j]) => {
      const isThumb = i <= 4 && j <= 4;
      const [x1, y1] = mapHand(handPts[i]);
      const [x2, y2] = mapHand(handPts[j]);
      gCtx.strokeStyle = isThumb ? "#facc15" : color;
      gCtx.lineWidth = isThumb ? 3.2 : 2.3;
      gCtx.beginPath();
      gCtx.moveTo(x1, y1);
      gCtx.lineTo(x2, y2);
      gCtx.stroke();
    });

    // Draw joints & highlight fingertips clearly
    const tipSet = new Set([4, 8, 12, 16, 20]);
    handPts.forEach((pt, idx) => {
      const [x, y] = mapHand(pt);
      const isTip = tipSet.has(idx);
      gCtx.beginPath();
      gCtx.arc(x, y, isTip ? 4.2 : 2.4, 0, 2 * Math.PI);
      gCtx.fillStyle = idx === 4 ? "#facc15" : (isTip ? "#ffffff" : "#94a3b8");
      gCtx.fill();
      if (isTip) {
        gCtx.strokeStyle = color;
        gCtx.lineWidth = 1.2;
        gCtx.stroke();
      }
    });
    gCtx.restore();
  }

  function drawGuideFrame(frames, idx) {
    const f = frames[idx];
    const w = guideCanvas.width;
    const h = guideCanvas.height;
    gCtx.clearRect(0, 0, w, h);

    // Left panel: connected torso + head + arms + wrist path
    gCtx.save();
    gCtx.beginPath();
    gCtx.rect(0, 0, BODY_PANEL_W, h);
    gCtx.clip();
    renderSkeleton(gCtx, BODY_PANEL_W, h, f, 0.9, guideMapper, false);

    // Fading wrist trails + direction arrow tip
    const trailDefs = [
      { key: "left_hand", color: "56, 189, 248" },
      { key: "right_hand", color: "236, 72, 153" },
    ];
    trailDefs.forEach(({ key, color }) => {
      const pts = [];
      for (let k = Math.max(0, idx - 8); k <= idx; k++) {
        const hand = frames[k][key];
        if (hand && hand.length > 0) pts.push(guideMapper(hand[0]));
      }
      if (pts.length > 1) {
        gCtx.beginPath();
        gCtx.arc(pts[0][0], pts[0][1], 4, 0, 2 * Math.PI);
        gCtx.strokeStyle = `rgba(${color}, 0.5)`;
        gCtx.lineWidth = 1.5;
        gCtx.stroke();
      }
      for (let i = 1; i < pts.length; i++) {
        const alpha = (i / pts.length) * 0.85;
        gCtx.strokeStyle = `rgba(${color}, ${alpha.toFixed(2)})`;
        gCtx.lineWidth = 3.2;
        gCtx.beginPath();
        gCtx.moveTo(pts[i - 1][0], pts[i - 1][1]);
        gCtx.lineTo(pts[i][0], pts[i][1]);
        gCtx.stroke();
      }
    });

    gCtx.fillStyle = "rgba(15, 23, 42, 0.75)";
    gCtx.fillRect(6, 6, 92, 18);
    gCtx.fillStyle = "#94a3b8";
    gCtx.font = "bold 9.5px Inter, sans-serif";
    gCtx.fillText("MIRROR VIEW", 12, 18);
    gCtx.restore();

    // Vertical divider
    gCtx.strokeStyle = "#334155";
    gCtx.lineWidth = 1;
    gCtx.beginPath();
    gCtx.moveTo(BODY_PANEL_W + 2, 8);
    gCtx.lineTo(BODY_PANEL_W + 2, h - 8);
    gCtx.stroke();

    // Right panel: 3x Magnified Handshape Close-Ups (Right top, Left bottom)
    const boxX = BODY_PANEL_W + 10;
    const boxW = w - boxX - 8;
    const boxH = Math.floor((h - 24) / 2);
    drawHandInset(f.right_hand, boxX, 8, boxW, boxH, "#ec4899", "YOUR RIGHT HAND (3x)");
    drawHandInset(f.left_hand, boxX, 16 + boxH, boxW, boxH, "#38bdf8", "YOUR LEFT HAND (3x)");

    guideScrubberEl.max = Math.max(0, frames.length - 1);
    guideScrubberEl.value = idx;
    guideFrameLabelEl.textContent = `${idx + 1} / ${frames.length}`;
  }

  function startGuideLoop(frames) {
    if (guideTimer) clearInterval(guideTimer);
    if (!frames || frames.length === 0) return;
    guideTimer = setInterval(() => {
      if (!guidePlaying) return;
      drawGuideFrame(frames, guideFrameIdx);
      guideFrameIdx = (guideFrameIdx + 1) % frames.length;
    }, GUIDE_SPEEDS[guideSpeedIdx].ms);
  }

  function playGuideWord(word) {
    const rawFrames = signRefs[word];
    if (!rawFrames || rawFrames.length === 0) {
      gCtx.clearRect(0, 0, guideCanvas.width, guideCanvas.height);
      guideSummaryEl.textContent = "";
      guideVideoLinkEl.classList.add("hidden");
      guideIslrtcLinkEl.classList.add("hidden");
      return;
    }
    guideFramesActive = guideShowActiveOnly ? extractActiveGuideFrames(rawFrames) : rawFrames;
    guideMapper = buildClipMapper(guideFramesActive, BODY_PANEL_W, guideCanvas.height);
    guideFrameIdx = 0;
    guidePlaying = true;
    guidePlayBtn.textContent = "Pause";
    guideSummaryEl.textContent = describeSignMotion(guideFramesActive);
    guideHintEl.textContent = `Left: Mirror body position & arm trail • Right: 3x zoomed hand shapes (yellow = thumb). Drag the slider below to inspect slowly.`;
    guideVideoLinkEl.href = `https://www.youtube.com/results?search_query=${encodeURIComponent(`INCLUDE Indian Sign Language ${word}`)}`;
    guideIslrtcLinkEl.href = `https://indiansignlanguage.org/?s=${encodeURIComponent(word)}`;
    guideVideoLinkEl.classList.remove("hidden");
    guideIslrtcLinkEl.classList.remove("hidden");
    drawGuideFrame(guideFramesActive, 0);
    startGuideLoop(guideFramesActive);
  }

  guidePrevBtn.addEventListener("click", () => {
    if (!guideFramesActive.length) return;
    guidePlaying = false;
    guidePlayBtn.textContent = "Play";
    guideFrameIdx = (guideFrameIdx - 1 + guideFramesActive.length) % guideFramesActive.length;
    drawGuideFrame(guideFramesActive, guideFrameIdx);
  });

  guidePlayBtn.addEventListener("click", () => {
    guidePlaying = !guidePlaying;
    guidePlayBtn.textContent = guidePlaying ? "Pause" : "Play";
  });

  guideStepBtn.addEventListener("click", () => {
    if (!guideFramesActive.length) return;
    guidePlaying = false;
    guidePlayBtn.textContent = "Play";
    guideFrameIdx = (guideFrameIdx + 1) % guideFramesActive.length;
    drawGuideFrame(guideFramesActive, guideFrameIdx);
  });

  guideScrubberEl.addEventListener("input", () => {
    if (!guideFramesActive.length) return;
    guidePlaying = false;
    guidePlayBtn.textContent = "Play";
    guideFrameIdx = Math.min(guideFramesActive.length - 1, Math.max(0, Number(guideScrubberEl.value)));
    drawGuideFrame(guideFramesActive, guideFrameIdx);
  });

  guideSpeedBtn.addEventListener("click", () => {
    guideSpeedIdx = (guideSpeedIdx + 1) % GUIDE_SPEEDS.length;
    guideSpeedBtn.textContent = GUIDE_SPEEDS[guideSpeedIdx].label;
    if (guideFramesActive.length) {
      startGuideLoop(guideFramesActive);
    }
  });

  guideTrimBtn.addEventListener("click", () => {
    guideShowActiveOnly = !guideShowActiveOnly;
    guideTrimBtn.textContent = guideShowActiveOnly ? "View: Active Stroke" : "View: Full Clip";
    if (guideSelectEl.value) {
      playGuideWord(guideSelectEl.value);
    }
  });

  (async () => {
    try {
      const refResp = await fetch("/references");
      if (!refResp.ok) return;
      signRefs = await refResp.json();
      const allWords = Object.keys(signRefs).sort();
      if (allWords.length === 0) {
        guideSelectEl.innerHTML = `<option value="">Not generated yet</option>`;
        guideMatchCountEl.textContent = "0 words";
        guideHintEl.textContent = "Finish the Colab run and extract models/ to unlock Sign Guide animations.";
        return;
      }

      function applyGuideFilter(queryRaw, autoPlayTop = false) {
        const q = (queryRaw || "").trim().toLowerCase();
        const matches = q
          ? allWords
              .filter((w) => w.toLowerCase().includes(q))
              .sort((a, b) => {
                const aPref = a.toLowerCase().startsWith(q) ? 0 : 1;
                const bPref = b.toLowerCase().startsWith(q) ? 0 : 1;
                return aPref - bPref || a.localeCompare(b);
              })
          : allWords;

        guideMatchCountEl.textContent = q
          ? `${matches.length} ${matches.length === 1 ? "match" : "matches"}`
          : `${allWords.length} words`;

        if (matches.length === 0) {
          guideSelectEl.innerHTML = `<option value="">No matching word</option>`;
          guideSummaryEl.textContent = `No sign found for "${queryRaw.trim()}"`;
          guideHintEl.textContent = `Check spelling or clear the search box to browse all ${allWords.length} available signs.`;
          gCtx.clearRect(0, 0, guideCanvas.width, guideCanvas.height);
          guideFramesActive = [];
          guideScrubberEl.max = 0;
          guideScrubberEl.value = 0;
          guideFrameLabelEl.textContent = "0 / 0";
          guideVideoLinkEl.classList.add("hidden");
          guideIslrtcLinkEl.classList.add("hidden");
          return;
        }

        const prevWord = guideSelectEl.value;
        guideSelectEl.innerHTML = matches.map((w) => `<option value="${w}">${w}</option>`).join("");
        const chosen = !autoPlayTop && prevWord && matches.includes(prevWord) ? prevWord : matches[0];
        guideSelectEl.value = chosen;
        if (autoPlayTop || chosen !== prevWord) {
          playGuideWord(chosen);
        }
      }

      guideSelectEl.addEventListener("change", () => {
        if (guideSelectEl.value) playGuideWord(guideSelectEl.value);
      });
      guideSearchEl.addEventListener("input", () => applyGuideFilter(guideSearchEl.value, true));
      guideSearchEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && guideSelectEl.value) {
          e.preventDefault();
          playGuideWord(guideSelectEl.value);
        }
      });

      applyGuideFilter("", true);
    } catch (_) {
      guideSelectEl.innerHTML = `<option value="">Unavailable</option>`;
    }
  })();

  function speakText(text, force = false) {
    if ((voiceMuted && !force) || !text) return;
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = 1.0;
      utterance.pitch = 1.0;
      window.speechSynthesis.speak(utterance);
    }
  }

  async function initWebcam() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      cameraOverlayEl.textContent = "Webcam API unavailable. Open http://127.0.0.1:5000 in Chrome or Edge.";
      cameraOverlayEl.classList.remove("hidden");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
        audio: false
      });
      video.srcObject = stream;
      cameraOverlayEl.classList.add("hidden");
      video.onloadedmetadata = async () => {
        skeletonCanvas.width = video.videoWidth || 640;
        skeletonCanvas.height = video.videoHeight || 480;
        try {
          await video.play();
        } catch (_) {}
      };
    } catch (err) {
      console.error("Webcam access error:", err);
      cameraOverlayEl.textContent = `Camera error (${err.name}): ${err.message}. Allow camera access and close any other app using the webcam.`;
      cameraOverlayEl.classList.remove("hidden");
    }
  }

  function checkAmbientLighting(imageData) {
    const data = imageData.data;
    let totalBrightness = 0;
    const step = 8;
    let sampleCount = 0;
    for (let i = 0; i < data.length; i += 4 * step) {
      totalBrightness += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      sampleCount++;
    }
    const avgBrightness = totalBrightness / Math.max(1, sampleCount);
    if (avgBrightness < runtimeCfg.luxThreshold) {
      lightWarningEl.classList.remove("hidden");
    } else {
      lightWarningEl.classList.add("hidden");
    }
  }

  function streamLoop(timestamp) {
    requestAnimationFrame(streamLoop);
    if (cameraPaused) return;

    const elapsed = timestamp - lastFrameTime;
    if (elapsed < frameInterval) return;

    const nowMs = Date.now();
    if (awaitingAck && nowMs - lastEmitTime < runtimeCfg.ackTimeoutMs) {
      return;
    }

    lastFrameTime = timestamp - (elapsed % frameInterval);

    if (video.readyState === video.HAVE_ENOUGH_DATA && socket.connected) {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const frameData = ctx.getImageData(0, 0, canvas.width, canvas.height);
      checkAmbientLighting(frameData);

      awaitingAck = true;
      lastEmitTime = nowMs;

      canvas.toBlob(
        async (blob) => {
          if (!blob || !socket.connected) {
            awaitingAck = false;
            return;
          }
          const buf = await blob.arrayBuffer();
          socket.emit("video_frame", buf);
        },
        "image/jpeg",
        runtimeCfg.jpegQuality
      );

      frameCount++;
      if (nowMs - lastFpsUpdate >= 1000) {
        fpsCounterEl.textContent = frameCount;
        frameCount = 0;
        lastFpsUpdate = nowMs;
      }
    }
  }

  // Header & Sentence Action Buttons
  pauseCamBtn.addEventListener("click", () => {
    cameraPaused = !cameraPaused;
    pauseCamBtn.textContent = cameraPaused ? "Resume Camera" : "Pause Camera";
    if (cameraPaused) {
      liveReasonEl.textContent = "paused";
      fpsCounterEl.textContent = "0";
      cameraOverlayEl.textContent = "Camera Paused";
      cameraOverlayEl.classList.remove("hidden");
    } else {
      cameraOverlayEl.classList.add("hidden");
    }
  });

  muteBtn.addEventListener("click", () => {
    voiceMuted = !voiceMuted;
    muteBtn.textContent = voiceMuted ? "Voice: Muted" : "Voice: On";
    if (voiceMuted && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  });

  speakSentenceBtn.addEventListener("click", () => {
    const text = sentenceBufferEl.textContent.trim();
    if (text) speakText(text, true);
  });

  undoBtn.addEventListener("click", () => {
    socket.emit("undo_last_word");
  });

  copyBtn.addEventListener("click", async () => {
    const text = sentenceBufferEl.textContent.trim();
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      copyBtn.textContent = "Copied!";
      setTimeout(() => {
        copyBtn.textContent = "Copy";
      }, 1200);
    } catch (_) {}
  });

  clearBtn.addEventListener("click", () => {
    sentenceBufferEl.textContent = "";
    socket.emit("reset_sentence");
  });

  await initWebcam();
  requestAnimationFrame(streamLoop);
});
