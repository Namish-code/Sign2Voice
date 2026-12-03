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
  const holdRingCircleEl = document.getElementById("hold-ring-circle");
  const ringPctEl = document.getElementById("ring-pct");
  const top3El = document.getElementById("top3-candidates");
  const sentenceBufferEl = document.getElementById("sentence-buffer");
  const lightWarningEl = document.getElementById("light-warning");
  const connectionStatusEl = document.getElementById("connection-status");
  const connDotEl = document.getElementById("conn-dot");
  const fpsCounterEl = document.getElementById("fps-counter");
  const latencyCounterEl = document.getElementById("latency-counter");
  const modeBadgeEl = document.getElementById("model-mode-badge");
  const cameraOverlayEl = document.getElementById("camera-overlay");
  const commitToastEl = document.getElementById("commit-toast");

  const toggleGuideBtn = document.getElementById("toggle-guide-btn");
  const dashboardEl = document.getElementById("dashboard");
  const leftStudioEl = document.getElementById("left-studio");
  const rightStudioEl = document.getElementById("right-studio");
  const sentenceDockEl = document.getElementById("sentence-dock");
  const signGuideCardEl = document.getElementById("sign-guide-card");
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
  const guideSpeedGroup = document.getElementById("guide-speed-group");
  const guideSpeedButtons = Array.from(document.querySelectorAll(".guide-speed-pill"));
  const guideTrimBtn = document.getElementById("guide-trim-btn");
  const guideVideoLinkEl = document.getElementById("guide-video-link");
  const guideIslrtcLinkEl = document.getElementById("guide-islrtc-link");

  const RING_CIRCUMFERENCE = 2 * Math.PI * 35;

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
    connectionStatusEl.textContent = "Online";
    connectionStatusEl.style.color = "#4ade80";
    if (connDotEl) connDotEl.style.background = "#4ade80";
    awaitingAck = false;
  });

  socket.on("disconnect", () => {
    connectionStatusEl.textContent = "Offline";
    connectionStatusEl.style.color = "#f87171";
    if (connDotEl) connDotEl.style.background = "#f87171";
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

  function updateHoldRing(holdRatio) {
    const clamped = Math.min(1, Math.max(0, holdRatio || 0));
    const pct = Math.round(clamped * 100);
    if (holdRingCircleEl) {
      holdRingCircleEl.style.strokeDashoffset = (RING_CIRCUMFERENCE * (1 - clamped)).toFixed(1);
    }
    if (ringPctEl) ringPctEl.textContent = `${pct}%`;
  }

  function formatReasonText(reason, label) {
    switch (reason) {
      case "no_hands":
        return "Show hands in frame";
      case "dropped_frame_tolerated":
        return "Keep hands steady...";
      case "neutral_class":
        return "Resting / Idle (NEUTRAL)";
      case "below_min_conf":
        return "Hold clearer handshape";
      case "below_margin":
        return "Close match — refine fingers";
      case "cooldown":
        return "Pause briefly before next word";
      case "awaiting_pause_to_repeat":
        return "Relax hands 0.8s to repeat";
      case "holding":
        return `Locking "${label}"...`;
      case "committed":
        return `Committed "${label}"!`;
      default:
        return reason ? reason.replaceAll("_", " ") : "Scanning...";
    }
  }

  function triggerCommitFlash(word) {
    videoWrapper.classList.add("committed-flash");
    predictionCard.classList.add("committed-flash");
    commitToastEl.textContent = `Locked: ${word}`;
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
    updateHoldRing(1);

    if (sentence !== undefined) {
      sentenceBufferEl.textContent = sentence;
    }

    if (text && text !== "NEUTRAL") {
      triggerCommitFlash(text);
      speakText(text);
    }
  });

  socket.on("gesture_preview", (data) => {
    if (cameraPaused) return;
    const { text, confidence, hold_progress, top3, latency_ms, reason } = data;
    const displayLabel = text || "NEUTRAL";
    predictedWordEl.textContent = displayLabel;
    liveReasonEl.textContent = formatReasonText(reason, displayLabel);

    const confPct = Math.round((confidence || 0) * 100);
    const holdPct = Math.round((hold_progress || 0) * 100);

    confidenceValueEl.textContent = `${confPct}%`;
    confidenceFillEl.style.width = `${confPct}%`;
    holdValueEl.textContent = `${holdPct}%`;
    holdFillEl.style.width = `${holdPct}%`;
    updateHoldRing(hold_progress || 0);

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
    [5, 9], [9, 13], [13, 17], [0, 17],
  ];
  const POSE_CONNECTIONS = [[1, 2], [1, 3], [2, 4]];

  function renderSkeleton(targetCtx, w, h, data, pointScale = 1.0, mapFn = null, clearBg = true, ghostAlpha = 1.0) {
    if (clearBg) targetCtx.clearRect(0, 0, w, h);
    if (!data) return;

    targetCtx.save();
    if (ghostAlpha < 1.0) targetCtx.globalAlpha = ghostAlpha;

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

        if (ghostAlpha >= 0.99) {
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

          targetCtx.beginPath();
          targetCtx.moveTo(shMidX, shMidY);
          targetCtx.lineTo(nx, ny + headR * 0.65);
          targetCtx.strokeStyle = "rgba(74, 222, 128, 0.45)";
          targetCtx.lineWidth = 2.5 * pointScale;
          targetCtx.stroke();

          targetCtx.beginPath();
          targetCtx.ellipse(nx, ny - headR * 0.05, headR * 0.85, headR * 1.05, 0, 0, 2 * Math.PI);
          targetCtx.fillStyle = "rgba(148, 163, 184, 0.14)";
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
      }

      if (ghostAlpha >= 0.99) {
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
      }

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

      if (ghostAlpha >= 0.99) {
        data.pose.forEach((pt, idx) => {
          if (!pt || pt.length < 2) return;
          const [x, y] = toScreen(pt);
          targetCtx.beginPath();
          targetCtx.arc(x, y, (idx === 0 ? 3.5 : 5.2) * pointScale, 0, 2 * Math.PI);
          targetCtx.fillStyle = idx === 0 ? "#facc15" : "#4ade80";
          targetCtx.fill();
        });
      }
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
      if (ghostAlpha >= 0.99) {
        landmarks.forEach((pt) => {
          if (!pt) return;
          const [x, y] = toScreen(pt);
          targetCtx.beginPath();
          targetCtx.arc(x, y, 3.1 * pointScale, 0, 2 * Math.PI);
          targetCtx.fillStyle = "#ffffff";
          targetCtx.fill();
        });
      }
    }

    drawHand(data.left_hand, "#38bdf8");
    drawHand(data.right_hand, "#ec4899");
    targetCtx.restore();
  }

  socket.on("landmarks", (data) => {
    if (cameraPaused || !video.videoWidth || !video.videoHeight) return;
    if (skeletonCanvas.width !== video.videoWidth || skeletonCanvas.height !== video.videoHeight) {
      skeletonCanvas.width = video.videoWidth;
      skeletonCanvas.height = video.videoHeight;
    }
    renderSkeleton(sCtx, skeletonCanvas.width, skeletonCanvas.height, data, 1.0);
  });

  // =========================================================================
  // 60 FPS Smooth Sign Guide Engine (missing-frame bridge + lerp + trajectory)
  // =========================================================================
  let signRefs = {};
  let guideRafId = null;
  let guideFramesActive = [];
  let guideFloatIdx = 0;
  let guidePlaying = true;
  const START_HOLD_MS = 450;
  const END_HOLD_MS = 650;
  let guideSpeedFactor = 0.5;
  let guideShowActiveOnly = true;
  let guideMapper = null;
  let currentGuideWord = "";
  const BODY_PANEL_W = 330;

  function cloneFrame(f) {
    return {
      pose: (f.pose || []).map((p) => [p[0], p[1]]),
      left_hand: (f.left_hand || []).map((p) => [p[0], p[1]]),
      right_hand: (f.right_hand || []).map((p) => [p[0], p[1]]),
    };
  }

  function fillMissingHandGaps(frames) {
    const out = frames.map(cloneFrame);
    const n = out.length;
    ["pose", "left_hand", "right_hand"].forEach((key) => {
      let lastValid = -1;
      for (let i = 0; i < n; i++) {
        if (out[i][key].length > 0) {
          if (lastValid !== -1 && i - lastValid > 1 && i - lastValid <= 4) {
            const a = out[lastValid][key];
            const b = out[i][key];
            if (a.length === b.length) {
              const gap = i - lastValid;
              for (let k = lastValid + 1; k < i; k++) {
                const t = (k - lastValid) / gap;
                out[k][key] = a.map((pt, idx) => [
                  pt[0] + (b[idx][0] - pt[0]) * t,
                  pt[1] + (b[idx][1] - pt[1]) * t,
                ]);
              }
            }
          }
          lastValid = i;
        }
      }
    });
    return out;
  }

  function extractActiveGuideFrames(frames) {
    if (!frames || frames.length <= 6) return frames;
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
        if (f.right_hand.length && prev.right_hand.length) {
          step = Math.max(step, Math.hypot(f.right_hand[0][0] - prev.right_hand[0][0], f.right_hand[0][1] - prev.right_hand[0][1]));
        }
        if (f.left_hand.length && prev.left_hand.length) {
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

  function lerpLandmarkLists(a, b, alpha) {
    if (a.length && b.length && a.length === b.length) {
      return a.map((pt, i) => [
        pt[0] + (b[i][0] - pt[0]) * alpha,
        pt[1] + (b[i][1] - pt[1]) * alpha,
      ]);
    }
    return alpha < 0.5 ? (a.length ? a : b) : (b.length ? b : a);
  }

  function interpolateFrame(frames, floatIdx) {
    const n = frames.length;
    if (n === 0) return null;
    const clamped = Math.max(0, Math.min(n - 1, floatIdx));
    const i0 = Math.floor(clamped);
    const i1 = Math.min(n - 1, i0 + 1);
    const frac = clamped - i0;
    // Slight smoothstep blending so joint turns feel fluid
    const alpha = frac * frac * (3 - 2 * frac);
    const f0 = frames[i0];
    const f1 = frames[i1];
    return {
      pose: lerpLandmarkLists(f0.pose, f1.pose, alpha),
      left_hand: lerpLandmarkLists(f0.left_hand, f1.left_hand, alpha),
      right_hand: lerpLandmarkLists(f0.right_hand, f1.right_hand, alpha),
    };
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
    const fingerSpecs = [[5, 8], [9, 12], [13, 16], [17, 20]];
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
    if (y <= noseY + 0.05) return "face / head";
    if (y <= shY + 0.04) return "chin / shoulder";
    if (y <= shY + 0.16) return "chest level";
    return "lower torso";
  }

  function describeSignMotion(frames) {
    let lhCount = 0, rhCount = 0;
    const activeFrames = frames.filter((f) => f.left_hand.length || f.right_hand.length);
    frames.forEach((f) => {
      if (f.left_hand.length > 0) lhCount++;
      if (f.right_hand.length > 0) rhCount++;
    });
    const handsText =
      lhCount > 3 && rhCount > 3 ? "Both hands" :
      rhCount >= lhCount ? "Right hand (pink)" : "Left hand (blue)";

    const fStart = activeFrames[0] || frames[0];
    const fPeak = activeFrames[Math.floor(activeFrames.length / 2)] || fStart;
    const pickHand = (f) => (rhCount >= lhCount && f.right_hand.length ? f.right_hand : (f.left_hand.length ? f.left_hand : f.right_hand));

    const startH = pickHand(fStart);
    const peakH = pickHand(fPeak);
    const startZone = describeHandHeight(startH && startH[0], fStart.pose);
    const peakZone = describeHandHeight(peakH && peakH[0], fPeak.pose);
    const shape = classifyHandshape(peakH);

    return `${handsText} • ${startZone} → ${peakZone} (${shape})`;
  }

  function drawHandInset(handPts, boxX, boxY, boxW, boxH, color, title) {
    gCtx.save();
    gCtx.fillStyle = "rgba(15, 23, 42, 0.92)";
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
      gCtx.fillText("At rest", boxX + 54, boxY + boxH / 2 + 4);
      gCtx.restore();
      return;
    }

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

  function drawArrowhead(x1, y1, x2, y2, color) {
    const angle = Math.atan2(y2 - y1, x2 - x1);
    const len = 8;
    gCtx.fillStyle = color;
    gCtx.beginPath();
    gCtx.moveTo(x2, y2);
    gCtx.lineTo(x2 - len * Math.cos(angle - Math.PI / 6), y2 - len * Math.sin(angle - Math.PI / 6));
    gCtx.lineTo(x2 - len * Math.cos(angle + Math.PI / 6), y2 - len * Math.sin(angle + Math.PI / 6));
    gCtx.closePath();
    gCtx.fill();
  }

  function drawGuideScene(frames, floatIdx, phaseTag = "") {
    if (!frames || frames.length === 0) return;
    const interp = interpolateFrame(frames, floatIdx);
    if (!interp) return;

    const w = guideCanvas.width;
    const h = guideCanvas.height;
    gCtx.clearRect(0, 0, w, h);

    // Left panel: Ghost start pose + full path ribbon + smooth 60 FPS skeleton
    gCtx.save();
    gCtx.beginPath();
    gCtx.rect(0, 0, BODY_PANEL_W, h);
    gCtx.clip();

    // 1. Faint Ghost Start Pose so learner always sees where hands begin
    renderSkeleton(gCtx, BODY_PANEL_W, h, frames[0], 0.85, guideMapper, false, 0.18);

    // 2. Full dashed trajectory path + solid glowing progress trail with arrow
    const trailDefs = [
      { key: "left_hand", rgb: "56, 189, 248", hex: "#38bdf8" },
      { key: "right_hand", rgb: "236, 72, 153", hex: "#ec4899" },
    ];
    trailDefs.forEach(({ key, rgb, hex }) => {
      const fullPts = frames
        .map((fr) => (fr[key] && fr[key].length ? guideMapper(fr[key][0]) : null))
        .filter(Boolean);
      if (fullPts.length > 1) {
        gCtx.save();
        gCtx.setLineDash([4, 4]);
        gCtx.strokeStyle = `rgba(${rgb}, 0.25)`;
        gCtx.lineWidth = 2;
        gCtx.beginPath();
        fullPts.forEach((p, k) => (k === 0 ? gCtx.moveTo(p[0], p[1]) : gCtx.lineTo(p[0], p[1])));
        gCtx.stroke();
        gCtx.restore();

        // Start circle marker
        gCtx.beginPath();
        gCtx.arc(fullPts[0][0], fullPts[0][1], 4.2, 0, 2 * Math.PI);
        gCtx.fillStyle = `rgba(${rgb}, 0.8)`;
        gCtx.fill();
      }

      // Active highlighted path up to current floatIdx
      const curLimit = Math.floor(floatIdx);
      const curPts = [];
      for (let k = 0; k <= curLimit; k++) {
        if (frames[k][key] && frames[k][key].length) curPts.push(guideMapper(frames[k][key][0]));
      }
      if (interp[key] && interp[key].length) {
        curPts.push(guideMapper(interp[key][0]));
      }
      if (curPts.length > 1) {
        gCtx.strokeStyle = `rgba(${rgb}, 0.85)`;
        gCtx.lineWidth = 3;
        gCtx.beginPath();
        curPts.forEach((p, k) => (k === 0 ? gCtx.moveTo(p[0], p[1]) : gCtx.lineTo(p[0], p[1])));
        gCtx.stroke();
        const prevPt = curPts[curPts.length - 2];
        const tipPt = curPts[curPts.length - 1];
        if (Math.hypot(tipPt[0] - prevPt[0], tipPt[1] - prevPt[1]) > 4) {
          drawArrowhead(prevPt[0], prevPt[1], tipPt[0], tipPt[1], hex);
        }
      }
    });

    // 3. Interpolated foreground human pose + forearms + hands
    renderSkeleton(gCtx, BODY_PANEL_W, h, interp, 0.92, guideMapper, false, 1.0);

    // HUD corner pills inside guide
    gCtx.fillStyle = "rgba(2, 6, 23, 0.78)";
    gCtx.fillRect(6, 6, 86, 17);
    gCtx.fillStyle = "#94a3b8";
    gCtx.font = "bold 9px Inter, sans-serif";
    gCtx.fillText("MIRROR VIEW", 12, 18);

    if (phaseTag) {
      gCtx.fillStyle = phaseTag === "START POSE" ? "rgba(14, 165, 233, 0.85)" : "rgba(34, 197, 94, 0.85)";
      gCtx.fillRect(BODY_PANEL_W - 82, 6, 74, 17);
      gCtx.fillStyle = "#ffffff";
      gCtx.font = "bold 9px Inter, sans-serif";
      gCtx.fillText(phaseTag, BODY_PANEL_W - 74, 18);
    }
    gCtx.restore();

    // Vertical divider
    gCtx.strokeStyle = "rgba(56, 189, 248, 0.25)";
    gCtx.lineWidth = 1;
    gCtx.beginPath();
    gCtx.moveTo(BODY_PANEL_W + 2, 8);
    gCtx.lineTo(BODY_PANEL_W + 2, h - 8);
    gCtx.stroke();

    // Right panel: 3x Magnified Handshape Close-Ups
    const boxX = BODY_PANEL_W + 10;
    const boxW = w - boxX - 8;
    const boxH = Math.floor((h - 24) / 2);
    drawHandInset(interp.right_hand, boxX, 8, boxW, boxH, "#ec4899", "YOUR RIGHT HAND (3x)");
    drawHandInset(interp.left_hand, boxX, 16 + boxH, boxW, boxH, "#38bdf8", "YOUR LEFT HAND (3x)");

    const pct = frames.length > 1 ? Math.round((floatIdx / (frames.length - 1)) * 100) : 0;
    guideScrubberEl.value = pct;
    const snapNum = Math.min(frames.length, Math.round(floatIdx) + 1);
    guideFrameLabelEl.textContent = `${snapNum} / ${frames.length}`;
  }

  function stopGuideLoop() {
    if (guideRafId !== null) {
      cancelAnimationFrame(guideRafId);
      guideRafId = null;
    }
  }

  function computeMotionMs(frameCount, speedFactor) {
    const baseMs = Math.max(2000, (frameCount || 0) * 120);
    return baseMs / Math.max(0.1, speedFactor || 0.5);
  }

  function startGuideLoop(preserveProgress = false) {
    stopGuideLoop();
    if (!guideFramesActive || guideFramesActive.length === 0) return;

    const motionMs = computeMotionMs(guideFramesActive.length, guideSpeedFactor);
    const totalCycleMs = START_HOLD_MS + motionMs + END_HOLD_MS;
    const maxIdx = Math.max(0, guideFramesActive.length - 1);
    const startRatio = preserveProgress && maxIdx > 0 ? Math.min(1, Math.max(0, guideFloatIdx / maxIdx)) : 0;
    const initialOffsetMs = preserveProgress ? START_HOLD_MS + startRatio * motionMs : 0;
    let cycleStartMs = null;

    function tick(now) {
      if (!guidePlaying) {
        guideRafId = null;
        return;
      }
      if (cycleStartMs === null) {
        cycleStartMs = now - initialOffsetMs;
      }
      const elapsed = Math.max(0, now - cycleStartMs) % totalCycleMs;
      let phaseTag = "";

      if (elapsed < START_HOLD_MS) {
        guideFloatIdx = 0;
        phaseTag = "START POSE";
      } else if (elapsed < START_HOLD_MS + motionMs) {
        const p = (elapsed - START_HOLD_MS) / motionMs;
        guideFloatIdx = p * maxIdx;
      } else {
        guideFloatIdx = maxIdx;
        phaseTag = "END POSE";
      }

      drawGuideScene(guideFramesActive, guideFloatIdx, phaseTag);
      guideRafId = requestAnimationFrame(tick);
    }

    guideRafId = requestAnimationFrame(tick);
  }

  function playGuideWord(word) {
    currentGuideWord = word;
    const rawFrames = signRefs[word];
    if (!rawFrames || rawFrames.length === 0) {
      stopGuideLoop();
      gCtx.clearRect(0, 0, guideCanvas.width, guideCanvas.height);
      guideSummaryEl.textContent = "";
      guideVideoLinkEl.classList.add("hidden");
      guideIslrtcLinkEl.classList.add("hidden");
      return;
    }
    const cleanFrames = fillMissingHandGaps(rawFrames);
    guideFramesActive = guideShowActiveOnly ? extractActiveGuideFrames(cleanFrames) : cleanFrames;
    guideMapper = buildClipMapper(guideFramesActive, BODY_PANEL_W, guideCanvas.height);
    guideFloatIdx = 0;
    guidePlaying = true;
    guidePlayBtn.textContent = "Pause";
    guideSummaryEl.textContent = describeSignMotion(guideFramesActive);
    guideHintEl.textContent = `Faint silhouette = start pose • Dashed line + arrow = hand path • Yellow = thumb.`;
    guideVideoLinkEl.href = `https://www.youtube.com/results?search_query=${encodeURIComponent(`INCLUDE Indian Sign Language ${word}`)}`;
    guideIslrtcLinkEl.href = `https://indiansignlanguage.org/?s=${encodeURIComponent(word)}`;
    guideVideoLinkEl.classList.remove("hidden");
    guideIslrtcLinkEl.classList.remove("hidden");
    drawGuideScene(guideFramesActive, 0, "START POSE");
    startGuideLoop();
  }

  guidePrevBtn.addEventListener("click", () => {
    if (!guideFramesActive.length) return;
    guidePlaying = false;
    stopGuideLoop();
    guidePlayBtn.textContent = "Play";
    const curSnap = Math.round(guideFloatIdx);
    guideFloatIdx = (curSnap - 1 + guideFramesActive.length) % guideFramesActive.length;
    drawGuideScene(guideFramesActive, guideFloatIdx);
  });

  guidePlayBtn.addEventListener("click", () => {
    guidePlaying = !guidePlaying;
    guidePlayBtn.textContent = guidePlaying ? "Pause" : "Play";
    if (guidePlaying) {
      startGuideLoop(true);
    } else {
      stopGuideLoop();
    }
  });

  guideStepBtn.addEventListener("click", () => {
    if (!guideFramesActive.length) return;
    guidePlaying = false;
    stopGuideLoop();
    guidePlayBtn.textContent = "Play";
    const curSnap = Math.round(guideFloatIdx);
    guideFloatIdx = (curSnap + 1) % guideFramesActive.length;
    drawGuideScene(guideFramesActive, guideFloatIdx);
  });

  guideScrubberEl.addEventListener("input", () => {
    if (!guideFramesActive.length) return;
    guidePlaying = false;
    stopGuideLoop();
    guidePlayBtn.textContent = "Play";
    const pct = Math.min(100, Math.max(0, Number(guideScrubberEl.value))) / 100;
    guideFloatIdx = pct * Math.max(0, guideFramesActive.length - 1);
    drawGuideScene(guideFramesActive, guideFloatIdx);
  });

  if (guideSpeedGroup) {
    guideSpeedGroup.addEventListener("click", (e) => {
      const btn = e.target.closest(".guide-speed-pill");
      if (!btn) return;
      const nextSpeed = Number(btn.dataset.speed);
      if (!Number.isFinite(nextSpeed) || nextSpeed <= 0) return;
      guideSpeedFactor = nextSpeed;
      guideSpeedButtons.forEach((pill) => {
        const isMatch = pill === btn;
        pill.classList.toggle("active", isMatch);
        pill.setAttribute("aria-pressed", isMatch ? "true" : "false");
      });
      if (guideFramesActive.length) {
        guidePlaying = true;
        guidePlayBtn.textContent = "Pause";
        startGuideLoop(true);
      }
    });
  }

  guideTrimBtn.addEventListener("click", () => {
    guideShowActiveOnly = !guideShowActiveOnly;
    guideTrimBtn.textContent = guideShowActiveOnly ? "View: Active Stroke" : "View: Full Clip";
    if (currentGuideWord) {
      playGuideWord(currentGuideWord);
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
          stopGuideLoop();
          guideSummaryEl.textContent = `No sign found for "${queryRaw.trim()}"`;
          guideHintEl.textContent = `Check spelling or clear search to browse all ${allWords.length} signs.`;
          gCtx.clearRect(0, 0, guideCanvas.width, guideCanvas.height);
          guideFramesActive = [];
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

  let activeStream = null;
  let camToggling = false;

  function stopWebcam() {
    if (activeStream) {
      activeStream.getTracks().forEach((track) => track.stop());
      activeStream = null;
    }
    if (video.srcObject) {
      const srcTracks = typeof video.srcObject.getTracks === "function" ? video.srcObject.getTracks() : [];
      srcTracks.forEach((track) => track.stop());
      video.pause();
      video.srcObject = null;
    }
    sCtx.clearRect(0, 0, skeletonCanvas.width, skeletonCanvas.height);
    awaitingAck = false;
    fpsCounterEl.textContent = "0";
    latencyCounterEl.textContent = "-- ms";
    lightWarningEl.classList.add("hidden");
  }

  async function initWebcam() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      cameraOverlayEl.textContent = "Webcam API unavailable. Open http://127.0.0.1:5000 in Chrome or Edge.";
      cameraOverlayEl.classList.remove("hidden");
      return false;
    }
    stopWebcam();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
        audio: false,
      });
      if (cameraPaused) {
        stream.getTracks().forEach((track) => track.stop());
        return false;
      }
      activeStream = stream;
      video.srcObject = stream;
      cameraOverlayEl.classList.add("hidden");
      video.onloadedmetadata = async () => {
        skeletonCanvas.width = video.videoWidth || 640;
        skeletonCanvas.height = video.videoHeight || 480;
        try {
          await video.play();
        } catch (_) {}
      };
      return true;
    } catch (err) {
      console.error("Webcam access error:", err);
      cameraOverlayEl.textContent = `Camera error (${err.name}): ${err.message}. Allow camera access and close any other app using the webcam.`;
      cameraOverlayEl.classList.remove("hidden");
      return false;
    }
  }

  let lightCheckTick = 0;

  function checkAmbientLighting(imageData) {
    const data = imageData.data;
    let totalBrightness = 0;
    const step = 16;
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
      if (lightCheckTick % 15 === 0) {
        const frameData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        checkAmbientLighting(frameData);
      }
      lightCheckTick++;

      awaitingAck = true;
      lastEmitTime = nowMs;

      canvas.toBlob(
        async (blob) => {
          if (cameraPaused || !blob || !socket.connected) {
            awaitingAck = false;
            return;
          }
          const buf = await blob.arrayBuffer();
          if (!cameraPaused && socket.connected) {
            socket.emit("video_frame", buf);
          } else {
            awaitingAck = false;
          }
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

  let guideHidden = false;
  if (toggleGuideBtn && signGuideCardEl && dashboardEl && leftStudioEl && rightStudioEl && sentenceDockEl) {
    toggleGuideBtn.addEventListener("click", () => {
      guideHidden = !guideHidden;
      signGuideCardEl.classList.toggle("hidden", guideHidden);
      dashboardEl.classList.toggle("focus-cam", guideHidden);
      if (guideHidden) {
        rightStudioEl.appendChild(sentenceDockEl);
        stopGuideLoop();
      } else {
        leftStudioEl.appendChild(sentenceDockEl);
        if (guidePlaying && guideFramesActive.length) {
          startGuideLoop(true);
        }
      }
      toggleGuideBtn.textContent = guideHidden ? "Show Guide" : "Hide Guide";
    });
  }

  pauseCamBtn.addEventListener("click", async () => {
    if (camToggling) return;
    if (!cameraPaused) {
      cameraPaused = true;
      stopWebcam();
      pauseCamBtn.textContent = "Resume Cam";
      liveReasonEl.textContent = "Camera off";
      cameraOverlayEl.textContent = "Camera Off — Click Resume Cam";
      cameraOverlayEl.classList.remove("hidden");
    } else {
      camToggling = true;
      pauseCamBtn.disabled = true;
      pauseCamBtn.textContent = "Starting...";
      cameraPaused = false;
      const started = await initWebcam();
      camToggling = false;
      pauseCamBtn.disabled = false;
      if (started) {
        pauseCamBtn.textContent = "Pause Cam";
        liveReasonEl.textContent = "Show hands in frame";
      } else {
        cameraPaused = true;
        pauseCamBtn.textContent = "Resume Cam";
      }
    }
  });

  window.addEventListener("beforeunload", stopWebcam);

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
