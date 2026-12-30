(function () {
  const desktop = window.hanaDesktop || null;
  const API_BASE = desktop ? desktop.apiBaseUrl : window.location.origin;

  // DOM refs
  let canvas = document.getElementById("vtuber-canvas");
  const stage = canvas.parentElement;
  const bubble = document.getElementById("speech-bubble");
  const bubbleTranscript = document.getElementById("bubble-transcript");
  const bubbleText = document.getElementById("bubble-text");
  const bubbleSub = document.getElementById("bubble-sub");
  const bubbleCancelWrap = document.getElementById("bubble-cancel-wrap");
  const bubbleCancelBtn = document.getElementById("bubble-cancel-btn");
  const bubbleActions = document.getElementById("bubble-actions");
  const bubbleClose = document.getElementById("bubble-close");

  const dragHandle = document.getElementById("drag-handle");
  const micBtn = document.getElementById("mic-btn");
  const chatInput = document.getElementById("chat-input");
  const visionBtn = document.getElementById("vision-btn");
  const wakeBtn = document.getElementById("wake-btn");
  const wakeIndicator = document.getElementById("wake-indicator");
  const wakeIndicatorText = document.getElementById("wake-indicator-text");
  const poseBtn = document.getElementById("pose-btn");
  const posePopover = document.getElementById("pose-popover");
  const poseGrid = document.getElementById("pose-grid");
  const poseReset = document.getElementById("pose-reset");
  const settingsBtn = document.getElementById("settings-btn");
  const pinBtn = document.getElementById("pin-btn");
  const minBtn = document.getElementById("min-btn");
  const cleanBtn = document.getElementById("clean-btn");
  const restoreUiBtn = document.getElementById("restore-ui-btn");

  const settingsModal = document.getElementById("settings-modal");
  const settingsClose = document.getElementById("settings-close");
  const settingsStatus = document.getElementById("settings-status");
  const saveBtn = document.getElementById("btn-save-settings");

  let engine = null;
  let spriteManifest = { poses: [] };

  function recreateCanvas() {
    const fresh = document.createElement("canvas");
    fresh.id = "vtuber-canvas";
    canvas.replaceWith(fresh);
    canvas = fresh;
    bindCanvasInteractions();
    return fresh;
  }

  async function mountAvatarEngine() {
    if (engine) {
      try {
        engine.stopSpeech?.();
        engine.dispose?.();
      } catch (_) {}
      engine = null;
    }
    const cvs = recreateCanvas();
    engine = new (window.AkenoVTuberEngine || window.HanaVTuberEngine)(cvs, API_BASE);
    engine.setScale(currentConfig.character_scale || 1.0);
    engine.start();
    await engine.loadSprites(spriteManifest);
    buildPoseGrid(window.AKENO_2D_POSES || spriteManifest.poses || []);
  }

  const wakeListener = window.AkenoWakeWordListener
    ? new window.AkenoWakeWordListener(API_BASE, {
        shouldPause: () => Boolean(engine?.isSpeaking) || isRecording || isSending,
        onStatus: (state, msg) => {
          if (state === "off") {
            wakeBtn.classList.remove("active");
            wakeIndicator.classList.add("hidden");
            wakeIndicator.classList.remove("hearing", "followup");
            return;
          }
          wakeBtn.classList.add("active");
          wakeIndicator.classList.remove("hidden", "hearing", "followup");
          if (state === "standby") {
            wakeIndicatorText.textContent = `Siaga: katakan "Hey Akeno"...`;
          } else if (state === "hearing") {
            wakeIndicatorText.textContent = "Mendengarkan suara...";
            wakeIndicator.classList.add("hearing");
          } else if (state === "followup") {
            wakeIndicatorText.textContent = "Menunggu perintah berikutnya...";
            wakeIndicator.classList.add("followup");
          } else if (state === "error") {
            wakeIndicatorText.textContent = msg || "Mikrofon siaga gagal.";
          }
        },
        onTrigger: (data) => {
          const emotion = data.emotion || "listening";
          const transcriptLabel = data.mode === "command" ? (data.command || data.transcript) : data.transcript;
          showBubble(data.reply || "...", emotion, data.actions || [], transcriptLabel || "", 16000, data.speech_text || "");
          engine.setEmotion(emotion, data.mode === "wake" ? 0 : 4800);
          const finishWake = () => {
            if (data.mode === "wake") {
              wakeListener.enterFollowupWindow(10000);
            } else if (engine.activeEmotion !== "neutral") {
              engine.setEmotion(engine.activeEmotion, 1600);
            }
          };
          if (data.audio_base64) {
            engine.playSpeechBase64(data.audio_base64, finishWake);
          } else {
            finishWake();
          }
        },
      })
    : null;

  let currentConfig = {};
  let allApps = [];
  let mediaRecorder = null;
  let audioChunks = [];
  let isRecording = false;
  let isSending = false;
  let alwaysOnTop = true;
  let lastClickThrough = null;
  let bubbleTimer = null;
  let activeRequestController = null;
  let activeTtsController = null;
  let cancelRevealTimer = null;

  function abortDeferredTts() {
    if (activeTtsController) {
      try { activeTtsController.abort(); } catch (_) {}
      activeTtsController = null;
    }
  }

  async function playOrFetchDeferredAudio(data, onSpeechDone) {
    if (!data) return;
    if (data.audio_base64) {
      engine.playSpeechBase64(data.audio_base64, onSpeechDone);
      return;
    }
    if (!data.tts_pending) return;

    abortDeferredTts();
    const ttsCtrl = new AbortController();
    activeTtsController = ttsCtrl;
    try {
      const resp = await fetch(`${API_BASE}/api/tts`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: data.speech_text || data.reply || "",
          emotion: data.emotion || "neutral",
          speech_lang: data.speech_lang || "auto",
        }),
        signal: ttsCtrl.signal,
      });
      if (!resp.ok || ttsCtrl.signal.aborted) return;
      const ttsData = await resp.json();
      if (ttsCtrl.signal.aborted) return;
      if (ttsData?.audio_base64) {
        if (bubbleTimer) clearTimeout(bubbleTimer);
        engine.playSpeechBase64(ttsData.audio_base64, () => {
          if (onSpeechDone) onSpeechDone();
          bubbleTimer = setTimeout(() => {
            if (!engine?.isSpeaking) bubble.classList.add("hidden");
          }, 5500);
        });
      }
    } catch (err) {
      if (err?.name !== "AbortError") {
        console.warn("[TTS] Deferred audio fetch failed:", err);
      }
    } finally {
      if (activeTtsController === ttsCtrl) {
        activeTtsController = null;
      }
    }
  }

  function beginCancellableRequest(delayMs = 4500) {
    if (cancelRevealTimer) clearTimeout(cancelRevealTimer);
    bubbleCancelWrap?.classList.add("hidden");
    const controller = new AbortController();
    activeRequestController = controller;
    cancelRevealTimer = setTimeout(() => {
      if (activeRequestController === controller && isSending) {
        bubbleCancelWrap?.classList.remove("hidden");
      }
    }, delayMs);
    return controller;
  }

  function endCancellableRequest(controller) {
    if (activeRequestController === controller) {
      if (cancelRevealTimer) clearTimeout(cancelRevealTimer);
      cancelRevealTimer = null;
      activeRequestController = null;
      isSending = false;
      bubbleCancelWrap?.classList.add("hidden");
    }
  }

  function cancelActiveRequest() {
    if (!activeRequestController) return;
    const ctrl = activeRequestController;
    activeRequestController = null;
    if (cancelRevealTimer) clearTimeout(cancelRevealTimer);
    cancelRevealTimer = null;
    bubbleCancelWrap?.classList.add("hidden");
    isSending = false;
    abortDeferredTts();
    try { ctrl.abort(); } catch (_) {}
    engine?.stopSpeech?.();
    engine?.setEmotion("neutral", 0);
    showBubble("Perintah dibatalkan.", "neutral", [], "", 2600);
  }

  bubbleCancelBtn?.addEventListener("click", cancelActiveRequest);
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && activeRequestController && settingsModal.classList.contains("hidden")) {
      e.preventDefault();
      cancelActiveRequest();
    }
  });

  function showBubble(text, emotion = "neutral", actions = [], transcript = "", autoHideMs = 16000, speechText = "") {
    if (bubbleTimer) clearTimeout(bubbleTimer);
    bubbleText.textContent = text;

    if (bubbleSub) {
      const sp = String(speechText || "").trim();
      if (sp && sp !== String(text || "").trim()) {
        bubbleSub.textContent = sp;
        bubbleSub.classList.remove("hidden");
      } else {
        bubbleSub.textContent = "";
        bubbleSub.classList.add("hidden");
      }
    }

    if (transcript) {
      bubbleTranscript.textContent = `Kamu: "${transcript}"`;
      bubbleTranscript.classList.remove("hidden");
    } else {
      bubbleTranscript.classList.add("hidden");
    }

    bubbleActions.innerHTML = "";
    if (actions && actions.length > 0) {
      actions.forEach((a) => {
        const pill = document.createElement("span");
        pill.className = "action-pill";
        pill.textContent = `✓ ${a}`;
        bubbleActions.appendChild(pill);
      });
      bubbleActions.classList.remove("hidden");
    } else {
      bubbleActions.classList.add("hidden");
    }

    bubble.classList.remove("hidden");
    if (autoHideMs > 0) {
      bubbleCancelWrap?.classList.add("hidden");
      bubbleTimer = setTimeout(() => {
        if (!engine?.isSpeaking) bubble.classList.add("hidden");
      }, autoHideMs);
    }
  }

  bubbleClose.addEventListener("click", () => bubble.classList.add("hidden"));

  function bindCanvasInteractions() {
    if (desktop && desktop.isElectron) {
      if (!window._akenoCharDragBound) {
        window._akenoCharDragBound = true;
        window.addEventListener("mousemove", (e) => {
          if (!window._akenoCharDown) return;
          if (Math.hypot(e.screenX - window._akenoCharStartX, e.screenY - window._akenoCharStartY) > 5) {
            window._akenoCharDragged = true;
          }
          if (window._akenoCharDragged) {
            desktop.moveWindow(e.screenX - window._akenoCharLastX, e.screenY - window._akenoCharLastY);
            window._akenoCharLastX = e.screenX;
            window._akenoCharLastY = e.screenY;
          }
        });
        window.addEventListener("mouseup", () => {
          if (window._akenoCharDown && !window._akenoCharDragged && engine) {
            engine.triggerBounce("wink", 2400);
          }
          window._akenoCharDown = false;
        });
      }
      canvas.addEventListener("mousedown", (e) => {
        if (e.button !== 0 || !engine || !engine.isPointOverCharacter(e.clientX, e.clientY)) return;
        window._akenoCharDown = true;
        window._akenoCharDragged = false;
        window._akenoCharStartX = window._akenoCharLastX = e.screenX;
        window._akenoCharStartY = window._akenoCharLastY = e.screenY;
      });
    }
  }

  // --- Click-through management for transparent Electron desktop overlay ---
  if (desktop && desktop.isElectron) {
    const updateHitTest = (e) => {
      if (!engine) return;
      if (!settingsModal.classList.contains("hidden") || !posePopover.classList.contains("hidden")) {
        if (lastClickThrough !== false) {
          desktop.setIgnoreMouseEvents(false);
          lastClickThrough = false;
        }
        return;
      }
      const el = document.elementFromPoint(e.clientX, e.clientY);
      const overInteractive = Boolean(el && el.closest(".interactive"));
      const overCharacter = engine.isPointOverCharacter(e.clientX, e.clientY);
      const shouldIgnore = !(overInteractive || overCharacter);
      if (shouldIgnore !== lastClickThrough) {
        desktop.setIgnoreMouseEvents(shouldIgnore, { forward: true });
        lastClickThrough = shouldIgnore;
      }
    };
    window.addEventListener("mousemove", updateHitTest);
    bindCanvasInteractions();
  } else {
    // Browser preview helper: clean matte studio charcoal
    document.body.style.background = "#121216";
  }

  // --- Drag window handle (main composer grip + Settings header/hero/footer) ---
  if (desktop && desktop.isElectron) {
    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    const startDrag = (e) => {
      if (e.button !== 0) return;
      dragging = true;
      lastX = e.screenX;
      lastY = e.screenY;
      document.body.classList.add("window-dragging");
      e.preventDefault();
    };
    const stopDrag = () => {
      if (!dragging) return;
      dragging = false;
      document.body.classList.remove("window-dragging");
    };
    dragHandle.addEventListener("mousedown", startDrag);
    settingsModal?.querySelectorAll(".modal-topbar, .modal-hero, .modal-footer").forEach((zone) => {
      zone.addEventListener("mousedown", (e) => {
        if (e.target.closest("button, input, select, textarea, a, label")) return;
        startDrag(e);
      });
    });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      const dx = e.screenX - lastX;
      const dy = e.screenY - lastY;
      lastX = e.screenX;
      lastY = e.screenY;
      desktop.moveWindow(dx, dy);
    });
    window.addEventListener("mouseup", stopDrag);
    window.addEventListener("blur", stopDrag);
  }

  // --- Clean / Zen Mode (hide all controls) ---
  function setCleanMode(enabled, persist = true) {
    const isClean = Boolean(enabled);
    document.body.classList.toggle("clean-mode", isClean);
    restoreUiBtn?.classList.toggle("hidden", !isClean);
    if (isClean) {
      posePopover.classList.add("hidden");
      poseBtn.classList.remove("active");
      settingsModal.classList.add("hidden");
    }
    currentConfig.clean_mode = isClean;
    if (persist) {
      fetch(`${API_BASE}/api/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ clean_mode: isClean }),
      }).catch(() => {});
    }
  }

  cleanBtn?.addEventListener("click", () => setCleanMode(true));
  restoreUiBtn?.addEventListener("click", () => setCleanMode(false));
  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "h") {
      e.preventDefault();
      setCleanMode(!document.body.classList.contains("clean-mode"));
    }
  });

  // --- Pin & Minimize ---
  pinBtn.addEventListener("click", () => {
    alwaysOnTop = !alwaysOnTop;
    pinBtn.classList.toggle("active", alwaysOnTop);
    if (desktop) desktop.setAlwaysOnTop(alwaysOnTop);
  });
  minBtn.addEventListener("click", () => {
    if (desktop) desktop.minimizeWindow();
  });

  if (desktop) {
    desktop.onOpenSettings(() => {
      if (document.body.classList.contains("clean-mode")) setCleanMode(false);
      openSettings();
    });
    desktop.onAlwaysOnTopChanged((val) => {
      alwaysOnTop = Boolean(val);
      pinBtn.classList.toggle("active", alwaysOnTop);
    });
    desktop.onToggleCleanMode?.(() => {
      setCleanMode(!document.body.classList.contains("clean-mode"));
    });
    desktop.onSetSpeechLanguage?.(async (lang) => {
      const labels = {
        auto: "Otomatis (ID / JP / EN)",
        id: "Indonesia Ekspresif HD",
        ja_sub_id: "Suara Jepang + Teks Indo",
        en_sub_id: "Suara Inggris + Teks Indo",
        ja: "Jepang Penuh (日本語)",
        en: "Inggris Penuh (English)",
      };
      currentConfig.speech_language = lang;
      try {
        await fetch(`${API_BASE}/api/config`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ speech_language: lang }),
        });
        showBubble(`Mode bahasa suara: ${labels[lang] || lang}`, "happy", [], "", 4500);
      } catch (_) {}
    });
    desktop.onStopPiano?.(async () => {
      try {
        await fetch(`${API_BASE}/api/piano/stop`, { method: "POST" });
        showBubble("Permainan piano Roblox dihentikan.", "neutral", [], "", 3000);
      } catch (_) {}
    });
    desktop.onSetPersonalityMode?.(async (mode) => {
      const labels = {
        onee_san: "Onee-san Elegan",
        tsundere: "Manja Tsundere",
        cheerful: "Ceria Manis",
      };
      currentConfig.personality_mode = mode;
      try {
        await fetch(`${API_BASE}/api/config`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ personality_mode: mode }),
        });
        const line = mode === "tsundere"
          ? "Hmph! B-bukan berarti aku mau berubah buat kamu ya... tapi ya sudahlah~"
          : (mode === "cheerful" ? "Yeay~! Mulai sekarang aku makin ceria buat kamu!" : "Ara ara~ Baik, aku kembali lembut seperti biasa~");
        showBubble(line, mode === "tsundere" ? "shy" : "happy", [`Kepribadian: ${labels[mode] || mode}`], "", 5000);
      } catch (_) {}
    });
  }

  // --- Chat sending ---
  async function sendTextMessage(message) {
    const text = message.trim();
    if (!text || isSending) return;
    abortDeferredTts();
    engine?.stopSpeech?.();
    isSending = true;
    chatInput.value = "";
    const controller = beginCancellableRequest(4500);
    engine.setEmotion("thinking", 0);
    showBubble("Akeno sedang berpikir...", "thinking", [], "", 0);

    try {
      const resp = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, defer_tts: true }),
        signal: controller.signal,
      });
      const data = await resp.json();
      if (controller.signal.aborted) return;
      const emotion = data.emotion || "neutral";
      const reply = data.reply || "...";
      const actions = data.actions || [];
      showBubble(reply, emotion, actions, "", 24000, data.speech_text || "");
      engine.setEmotion(emotion, emotion === "neutral" ? 0 : 5200);
      endCancellableRequest(controller);
      playOrFetchDeferredAudio(data, () => {
        if (engine.activeEmotion !== "neutral") {
          engine.setEmotion(engine.activeEmotion, 1600);
        }
      });
    } catch (err) {
      if (err?.name === "AbortError" || controller.signal.aborted) return;
      engine.setEmotion("surprised", 3500);
      showBubble("Akeno tidak bisa terhubung ke server backend.", "surprised");
    } finally {
      endCancellableRequest(controller);
    }
  }

  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") sendTextMessage(chatInput.value);
  });

  // --- Screen-Awareness (Vision) button ---
  async function triggerScreenVision() {
    if (isSending) return;
    abortDeferredTts();
    engine?.stopSpeech?.();
    const prompt = chatInput.value.trim();
    chatInput.value = "";
    isSending = true;
    const controller = beginCancellableRequest(4500);
    engine.setEmotion("thinking", 0);
    showBubble("Akeno sedang melihat layarmu...", "thinking", [], "", 0);
    try {
      const resp = await fetch(`${API_BASE}/api/vision-chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: prompt, defer_tts: true }),
        signal: controller.signal,
      });
      const data = await resp.json();
      if (controller.signal.aborted) return;
      const emotion = data.emotion || "thinking";
      showBubble(data.reply || "...", emotion, data.actions || [], prompt ? `[Layar] ${prompt}` : "Lihat layar", 24000, data.speech_text || "");
      engine.setEmotion(emotion, 5200);
      endCancellableRequest(controller);
      playOrFetchDeferredAudio(data, () => {
        if (engine.activeEmotion !== "neutral") engine.setEmotion(engine.activeEmotion, 1600);
      });
    } catch (err) {
      if (err?.name === "AbortError" || controller.signal.aborted) return;
      engine.setEmotion("surprised", 3500);
      showBubble("Akeno gagal membaca layar saat ini.", "surprised");
    } finally {
      endCancellableRequest(controller);
    }
  }
  visionBtn.addEventListener("click", triggerScreenVision);

  // --- Hands-Free Wake Word Toggle ---
  async function toggleWakeWord(forceState = null) {
    if (!wakeListener) return;
    const next = forceState !== null ? Boolean(forceState) : !wakeListener.isRunning();
    if (next) {
      const ok = await wakeListener.start();
      if (ok) {
        showBubble("Mode siaga aktif~ Cukup panggil 'Hey Akeno' kapan saja.", "listening", ["Mode Siaga aktif"], "", 5000);
      }
    } else {
      wakeListener.stop();
    }
  }
  wakeBtn.addEventListener("click", () => toggleWakeWord());

  // --- Microphone Recording (Voice Chat) ---
  async function toggleMic() {
    if (isRecording) {
      mediaRecorder?.stop();
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showBubble("Browser/sistem tidak menyediakan akses mikrofon.", "surprised");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : "audio/webm";
      mediaRecorder = new MediaRecorder(stream, { mimeType });
      audioChunks = [];
      mediaRecorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) audioChunks.push(ev.data);
      };
      mediaRecorder.onstop = async () => {
        isRecording = false;
        micBtn.classList.remove("recording");
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(audioChunks, { type: mimeType });
        if (blob.size < 400) {
          engine.setEmotion("neutral", 0);
          return;
        }
        await uploadVoiceBlob(blob);
      };
      isRecording = true;
      micBtn.classList.add("recording");
      engine.setEmotion("listening", 0);
      showBubble("Akeno mendengarkan... Klik mikrofon lagi untuk berhenti.", "listening", [], "", 0);
      mediaRecorder.start();
    } catch (err) {
      showBubble("Izin mikrofon ditolak atau mikrofon tidak ditemukan.", "surprised");
      engine.setEmotion("surprised", 3000);
    }
  }

  async function uploadVoiceBlob(blob) {
    abortDeferredTts();
    engine?.stopSpeech?.();
    isSending = true;
    const controller = beginCancellableRequest(4500);
    engine.setEmotion("thinking", 0);
    showBubble("Akeno sedang memproses suaramu...", "thinking", [], "", 0);

    try {
      const form = new FormData();
      form.append("audio", blob, "voice.webm");
      form.append("defer_tts", "true");
      const resp = await fetch(`${API_BASE}/api/voice-chat`, {
        method: "POST",
        body: form,
        signal: controller.signal,
      });
      const data = await resp.json();
      if (controller.signal.aborted) return;
      const emotion = data.emotion || "neutral";
      showBubble(data.reply || "...", emotion, data.actions || [], data.transcript || "", 24000, data.speech_text || "");
      engine.setEmotion(emotion, emotion === "neutral" ? 0 : 5200);
      endCancellableRequest(controller);
      playOrFetchDeferredAudio(data, () => {
        if (engine.activeEmotion !== "neutral") engine.setEmotion(engine.activeEmotion, 1600);
      });
    } catch (err) {
      if (err?.name === "AbortError" || controller.signal.aborted) return;
      engine.setEmotion("surprised", 3500);
      showBubble("Gagal mengirim suara ke server backend.", "surprised");
    } finally {
      endCancellableRequest(controller);
    }
  }

  micBtn.addEventListener("click", toggleMic);

  // --- Pose Studio Popover ---
  poseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    posePopover.classList.toggle("hidden");
    poseBtn.classList.toggle("active", !posePopover.classList.contains("hidden"));
    if (desktop) desktop.setIgnoreMouseEvents(false);
  });
  document.addEventListener("click", (e) => {
    if (!posePopover.classList.contains("hidden") && !posePopover.contains(e.target) && !poseBtn.contains(e.target)) {
      posePopover.classList.add("hidden");
      poseBtn.classList.remove("active");
    }
  });
  poseReset.addEventListener("click", () => {
    engine.clearPoseOverride();
    poseGrid.querySelectorAll(".pose-chip").forEach((c) => c.classList.remove("active"));
  });

  function buildPoseGrid(poses) {
    poseGrid.innerHTML = "";
    poses.forEach((p) => {
      const btn = document.createElement("button");
      btn.className = "pose-chip";
      btn.textContent = p.label || p.id;
      btn.title = p.id;
      btn.addEventListener("click", () => {
        poseGrid.querySelectorAll(".pose-chip").forEach((c) => c.classList.remove("active"));
        btn.classList.add("active");
        engine.setPoseOverride(p.id, 0);
      });
      poseGrid.appendChild(btn);
    });
  }

  // --- Settings Modal ---
  const tabBtns = document.querySelectorAll(".tab-btn");
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabBtns.forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });

  const providerSelect = document.getElementById("cfg-provider");
  const updateProviderVisibility = () => {
    const val = providerSelect.value;
    document.querySelectorAll("[data-provider-group]").forEach((el) => {
      el.classList.toggle("hidden", el.dataset.providerGroup !== val);
    });
  };
  providerSelect.addEventListener("change", updateProviderVisibility);

  const scaleInput = document.getElementById("cfg-scale");
  const scaleLabel = document.getElementById("scale-label");
  scaleInput.addEventListener("input", () => {
    const s = parseFloat(scaleInput.value);
    scaleLabel.textContent = `${Math.round(s * 100)}%`;
    engine.setScale(s);
  });

  async function refreshOllamaModels() {
    const url = document.getElementById("cfg-ollama-url").value.trim();
    const sel = document.getElementById("cfg-ollama-model");
    try {
      const r = await fetch(`${API_BASE}/api/ollama/models?url=${encodeURIComponent(url)}`);
      const d = await r.json();
      sel.innerHTML = "";
      const list = d.models || [];
      if (list.length === 0) {
        const opt = document.createElement("option");
        opt.value = currentConfig.ollama_model || "llama3.2";
        opt.textContent = `${opt.value} (Ollama belum terdeteksi)`;
        sel.appendChild(opt);
        return;
      }
      list.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m;
        if (m === currentConfig.ollama_model) opt.selected = true;
        sel.appendChild(opt);
      });
    } catch (_) {}
  }
  document.getElementById("btn-refresh-ollama").addEventListener("click", refreshOllamaModels);

  const nrModelSelect = document.getElementById("cfg-ninerouter-model-select");
  const nrModelInput = document.getElementById("cfg-ninerouter-model");
  const nrStatusText = document.getElementById("ninerouter-status-text");
  nrModelSelect?.addEventListener("change", () => {
    nrModelInput.value = nrModelSelect.value;
  });

  function syncNineRouterSelect(modelId) {
    if (!nrModelSelect) return;
    const exists = Array.from(nrModelSelect.options).some((o) => o.value === modelId);
    if (exists) nrModelSelect.value = modelId;
  }

  async function refreshNineRouterModels() {
    const url = document.getElementById("cfg-ninerouter-url").value.trim() || "http://127.0.0.1:20128/v1";
    const typedKey = document.getElementById("cfg-ninerouter-key").value.trim();
    if (nrStatusText) nrStatusText.textContent = "Memeriksa 9Router & daftar model...";
    try {
      const r = await fetch(`${API_BASE}/api/ninerouter/models`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, api_key: typedKey }),
      });
      const d = await r.json();
      nrModelSelect.innerHTML = "";
      const list = d.models || [];
      if (!d.ok) {
        if (nrStatusText) nrStatusText.textContent = d.error || "9Router belum siap. Dashboard: http://localhost:20128";
        return;
      }
      if (list.length === 0) {
        if (nrStatusText) nrStatusText.textContent = "9Router aktif, tapi belum ada provider/model terhubung di http://localhost:20128.";
        return;
      }
      const prev = nrModelInput.value.trim();
      list.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m;
        if (m === prev) opt.selected = true;
        nrModelSelect.appendChild(opt);
      });
      if (!prev && list.length > 0) nrModelInput.value = list[0];
      if (nrStatusText) nrStatusText.textContent = `9Router aktif — ${list.length} model siap dipakai (http://localhost:20128).`;
    } catch (_) {
      if (nrStatusText) nrStatusText.textContent = "Gagal menghubungi backend untuk cek 9Router.";
    }
  }
  document.getElementById("btn-refresh-ninerouter")?.addEventListener("click", refreshNineRouterModels);

  document.getElementById("btn-start-ninerouter")?.addEventListener("click", async () => {
    if (nrStatusText) nrStatusText.textContent = "Menyalakan 9Router lokal...";
    try {
      const r = await fetch(`${API_BASE}/api/ninerouter/start`, { method: "POST" });
      const d = await r.json();
      if (d.running) {
        await refreshNineRouterModels();
      } else if (nrStatusText) {
        nrStatusText.textContent = d.error || "Gagal menyalakan 9Router.";
      }
    } catch (_) {
      if (nrStatusText) nrStatusText.textContent = "Gagal menyalakan 9Router dari backend.";
    }
  });

  // --- 9Router TTS Controls (/v1/audio/speech) ---
  const ttsProviderSelect = document.getElementById("cfg-tts-provider");
  const nrTtsGroup = document.getElementById("ninerouter-tts-group");
  const edgeTtsGroup = document.getElementById("edge-tts-group");
  const nrTtsSelect = document.getElementById("cfg-ninerouter-tts-select");
  const nrTtsInput = document.getElementById("cfg-ninerouter-tts-model");
  const nrTtsStatus = document.getElementById("ninerouter-tts-status");

  function updateTtsProviderVisibility() {
    const isNr = (ttsProviderSelect?.value || "edge") === "9router";
    nrTtsGroup?.classList.toggle("hidden", !isNr);
    edgeTtsGroup?.classList.toggle("hidden", isNr);
  }
  ttsProviderSelect?.addEventListener("change", updateTtsProviderVisibility);

  nrTtsSelect?.addEventListener("change", () => {
    if (nrTtsInput) nrTtsInput.value = nrTtsSelect.value;
  });

  function syncNineRouterTtsSelect(modelId) {
    if (!nrTtsSelect) return;
    const exists = Array.from(nrTtsSelect.options).some((o) => o.value === modelId);
    if (exists) nrTtsSelect.value = modelId;
  }

  async function refreshNineRouterTtsModels() {
    const url = document.getElementById("cfg-ninerouter-url")?.value.trim() || "http://127.0.0.1:20128/v1";
    const typedKey = document.getElementById("cfg-ninerouter-key")?.value.trim() || "";
    if (nrTtsStatus) nrTtsStatus.textContent = "Memuat daftar model TTS dari 9Router...";
    try {
      const r = await fetch(`${API_BASE}/api/ninerouter/tts-models`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, api_key: typedKey }),
      });
      const d = await r.json();
      if (!nrTtsSelect) return;
      nrTtsSelect.innerHTML = "";
      const list = d.models || [];
      if (!d.ok || list.length === 0) {
        if (nrTtsStatus) nrTtsStatus.textContent = d.error || "Belum ada model TTS tersedia di 9Router.";
        return;
      }
      const prev = nrTtsInput?.value.trim() || "";
      list.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m;
        if (m === prev) opt.selected = true;
        nrTtsSelect.appendChild(opt);
      });
      if (!prev && nrTtsInput) {
        nrTtsInput.value = list[0];
      } else if (prev) {
        syncNineRouterTtsSelect(prev);
      }
      if (nrTtsStatus) {
        nrTtsStatus.textContent = `9Router TTS aktif — ${list.length} model/voice siap dipakai (fallback otomatis ke Edge-TTS).`;
      }
    } catch (_) {
      if (nrTtsStatus) nrTtsStatus.textContent = "Gagal menghubungi backend untuk cek model 9Router TTS.";
    }
  }
  document.getElementById("btn-refresh-ninerouter-tts")?.addEventListener("click", refreshNineRouterTtsModels);

  const geminiModelSelect = document.getElementById("cfg-gemini-model-select");
  const geminiModelInput = document.getElementById("cfg-gemini-model");
  geminiModelSelect.addEventListener("change", () => {
    geminiModelInput.value = geminiModelSelect.value;
  });

  function syncGeminiSelect(modelId) {
    const exists = Array.from(geminiModelSelect.options).some((o) => o.value === modelId);
    if (exists) geminiModelSelect.value = modelId;
  }

  async function refreshGeminiModels() {
    const typedKey = document.getElementById("cfg-gemini-key").value.trim();
    settingsStatus.textContent = "Memuat daftar model Gemini...";
    try {
      const r = await fetch(`${API_BASE}/api/gemini/models`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: typedKey }),
      });
      const d = await r.json();
      if (!d.ok || !d.models || d.models.length === 0) {
        settingsStatus.textContent = d.error || "Tidak ada model Gemini ditemukan.";
        return;
      }
      const prev = geminiModelInput.value.trim();
      geminiModelSelect.innerHTML = "";
      d.models.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = m.display_name && m.display_name !== m.id ? `${m.id} (${m.display_name})` : m.id;
        if (m.id === prev) opt.selected = true;
        geminiModelSelect.appendChild(opt);
      });
      if (!prev && d.models.length > 0) {
        geminiModelInput.value = d.models[0].id;
      }
      settingsStatus.textContent = `Ditemukan ${d.models.length} model Gemini aktif.`;
    } catch (_) {
      settingsStatus.textContent = "Gagal memuat daftar model Gemini.";
    }
  }
  document.getElementById("btn-refresh-gemini").addEventListener("click", refreshGeminiModels);

  function renderAppsList(filter = "") {
    const box = document.getElementById("apps-list");
    box.innerHTML = "";
    const q = filter.trim().toLowerCase();
    const shown = allApps.filter((a) => !q || a.name.toLowerCase().includes(q)).slice(0, 60);
    if (shown.length === 0) {
      box.innerHTML = `<div class="hint">Tidak ada aplikasi cocok.</div>`;
      return;
    }
    shown.forEach((a) => {
      const row = document.createElement("div");
      row.className = "app-item";
      row.innerHTML = `<span>${a.name}</span><span class="app-src">${a.source}</span>`;
      box.appendChild(row);
    });
  }
  document.getElementById("app-search").addEventListener("input", (e) => renderAppsList(e.target.value));
  document.getElementById("btn-rescan-apps").addEventListener("click", async () => {
    settingsStatus.textContent = "Memindai aplikasi laptop...";
    const r = await fetch(`${API_BASE}/api/apps/rescan`, { method: "POST" });
    const d = await r.json();
    allApps = d.apps || [];
    renderAppsList(document.getElementById("app-search").value);
    settingsStatus.textContent = `Ditemukan ${allApps.length} aplikasi.`;
  });

  const rvcPitchInput = document.getElementById("cfg-rvc-pitch");
  const rvcPitchLabel = document.getElementById("rvc-pitch-label");
  rvcPitchInput.addEventListener("input", () => {
    const v = parseInt(rvcPitchInput.value, 10) || 0;
    rvcPitchLabel.textContent = v > 0 ? `+${v}` : `${v}`;
  });
  const rvcIndexInput = document.getElementById("cfg-rvc-index");
  const rvcIndexLabel = document.getElementById("rvc-index-label");
  rvcIndexInput.addEventListener("input", () => {
    rvcIndexLabel.textContent = Number(rvcIndexInput.value).toFixed(2);
  });

  async function loadRvcStatus() {
    const el = document.getElementById("rvc-status-text");
    if (!el) return;
    try {
      const r = await fetch(`${API_BASE}/api/rvc/status`);
      const d = await r.json();
      if (d.ok) {
        const dev =
          d.cuda_available === true
            ? (d.gpu_name || "CUDA")
            : d.cuda_available === false
            ? "CPU"
            : "mode hemat RAM";
        const btag = d.backend === "onnx" ? "ONNX" : "PyTorch";
        const state = d.loaded ? "aktif di memori" : "belum dimuat";
        const memParts = [];
        if (typeof d.ram_mb === "number" && d.ram_mb > 0) memParts.push(`RAM ${d.ram_mb.toFixed(0)}MB`);
        if (d.loaded && typeof d.vram_mb === "number" && d.vram_mb > 0) memParts.push(`VRAM ${d.vram_mb.toFixed(0)}MB`);
        const memStr = memParts.length > 0 ? ` | ${memParts.join(" · ")}` : "";
        el.textContent = `${d.pth_file} [${btag}] | ${dev} | ${state}${memStr}`;
      } else {
        el.textContent = d.last_error || "Model RVC belum ditemukan.";
      }
    } catch (_) {
      el.textContent = "Gagal memeriksa status RVC.";
    }
  }

  document.getElementById("btn-rvc-unload")?.addEventListener("click", async () => {
    try {
      const r = await fetch(`${API_BASE}/api/rvc/unload`, { method: "POST" });
      const d = await r.json();
      if (d.ok) {
        settingsStatus.textContent = d.was_loaded
          ? `RAM RVC dikosongkan (RAM ${Number(d.ram_mb || 0).toFixed(0)} MB, VRAM ${Number(d.vram_mb || 0).toFixed(0)} MB).`
          : `RVC memang belum dimuat (RAM ${Number(d.ram_mb || 0).toFixed(0)} MB).`;
      } else {
        settingsStatus.textContent = "Gagal mengosongkan RAM RVC.";
      }
      loadRvcStatus();
    } catch (_) {
      settingsStatus.textContent = "Gagal menghubungi backend untuk mengosongkan RAM RVC.";
    }
  });

  async function loadVoiceProfile() {
    const box = document.getElementById("voice-profile-summary");
    if (!box) return;
    try {
      const r = await fetch(`${API_BASE}/api/voice-profile`);
      const d = await r.json();
      const p = d.profile || {};
      const m = p.reference_metrics || {};
      const c = p.tts_calibration || {};
      const src = p.source_type === "youtube" ? "YouTube" : (p.source_type === "local_file" ? "File Lokal" : "Preset Velvety");
      box.textContent = `Sumber: ${src} | F0: ${m.f0_median_hz || "-"}Hz | Pitch: ${c.pitch_delta_hz ?? 0}Hz | Tempo: ${c.rate_delta_pct ?? 0}% | Warmth: +${c.warmth_gain_db ?? 0}dB`;
    } catch (_) {
      box.textContent = "Profil suara belum dimuat.";
    }
  }

  document.getElementById("btn-learn-voice").addEventListener("click", async () => {
    const source = document.getElementById("voice-learn-source").value.trim();
    if (!source) {
      settingsStatus.textContent = "Masukkan URL YouTube atau path file audio.";
      return;
    }
    settingsStatus.textContent = "Menganalisis karakter suara...";
    try {
      const r = await fetch(`${API_BASE}/api/voice-profile/learn`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source }),
      });
      const d = await r.json();
      if (!r.ok || !d.ok) {
        settingsStatus.textContent = d.detail || "Gagal menganalisis audio.";
        return;
      }
      settingsStatus.textContent = "Profil suara berhasil diperbarui!";
      loadVoiceProfile();
    } catch (_) {
      settingsStatus.textContent = "Gagal menghubungi server analisis suara.";
    }
  });

  document.getElementById("btn-test-voice").addEventListener("click", async () => {
    const speechMode = document.getElementById("cfg-speech-language").value || "auto";
    const personality_mode = document.getElementById("cfg-personality-mode")?.value || currentConfig.personality_mode || "onee_san";
    const tts_provider = ttsProviderSelect?.value || currentConfig.tts_provider || "edge";
    const ninerouter_tts_model = nrTtsInput?.value.trim() || currentConfig.ninerouter_tts_model || "gemini/gemini-3.1-flash-tts-preview";
    const voice = document.getElementById("cfg-tts-voice").value;
    const rate = document.getElementById("cfg-tts-rate").value;
    const pitch = document.getElementById("cfg-tts-pitch").value;
    const style_enabled = document.getElementById("cfg-tts-style-enabled").checked;
    const style_preset = document.getElementById("cfg-tts-style-preset").value;
    const rvc_enabled = document.getElementById("cfg-rvc-enabled").checked;
    const rvc_pitch_shift = parseInt(rvcPitchInput.value, 10) || 0;
    const _riRaw = parseFloat(rvcIndexInput.value);
    const rvc_index_rate = Number.isFinite(_riRaw) ? _riRaw : 0.20;
    let testText = "Ara ara~ Halo, aku Akeno. Senang sekali bisa menemanimu hari ini. Ada yang mau kamu lakukan bersamaku?";
    let speech_lang = "id";
    let testEmotion = "wave";
    if (personality_mode === "tsundere") {
      testEmotion = "shy";
      if (speechMode === "ja_sub_id" || speechMode === "ja") {
        testText = "ふんっ、べ、別にあなたのために話してるわけじゃないんだからねっ…でも、今日もそばにいてあげる。";
        speech_lang = "ja";
      } else if (speechMode === "en_sub_id" || speechMode === "en") {
        testText = "Hmph! I-it's not like I wanted to talk to you or anything... but I suppose I can keep you company today.";
        speech_lang = "en";
      } else {
        testText = "Hmph! B-bukan berarti aku kangen kamu ya... tapi kalau kamu butuh bantuan, sini aku temenin.";
        speech_lang = "id";
      }
    } else if (speechMode === "ja_sub_id" || speechMode === "ja") {
      testText = "あらあら、こんにちは。私は朱乃よ。今日も一緒に楽しい時間を過ごしましょうね。";
      speech_lang = "ja";
    } else if (speechMode === "en_sub_id" || speechMode === "en") {
      testText = "Oh my, hello there. I am Akeno, your personal companion. What would you like us to do today?";
      speech_lang = "en";
    }
    try {
      if (tts_provider === "9router") {
        settingsStatus.textContent = rvc_enabled
          ? "Menghasilkan suara via 9Router TTS + RVC GPU..."
          : "Menghasilkan suara via 9Router TTS...";
      } else {
        settingsStatus.textContent = rvc_enabled ? "Mengonversi suara via RVC GPU..." : "Menghasilkan suara tes...";
      }
      const r = await fetch(`${API_BASE}/api/tts`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: testText,
          voice,
          rate,
          pitch,
          emotion: testEmotion,
          style_enabled,
          style_preset,
          rvc_enabled,
          rvc_pitch_shift,
          rvc_index_rate,
          speech_lang,
          personality_mode,
          tts_provider,
          ninerouter_tts_model,
        }),
      });
      const d = await r.json();
      if (d.audio_base64) {
        engine.setEmotion(testEmotion, 4500);
        engine.playSpeechBase64(d.audio_base64);
        settingsStatus.textContent = "Memutar tes suara!";
      }
    } catch (_) {
      settingsStatus.textContent = "Gagal memutar tes suara.";
    }
  });

  // --- Long-Term Memory Tab ---
  async function loadMemories() {
    const box = document.getElementById("memory-list");
    const nameInput = document.getElementById("mem-user-name");
    try {
      const r = await fetch(`${API_BASE}/api/memories`);
      const d = await r.json();
      nameInput.value = d.profile?.user_name || "";
      const facts = d.facts || [];
      box.innerHTML = "";
      if (facts.length === 0) {
        box.innerHTML = `<div class="hint">Belum ada catatan memori tersimpan.</div>`;
        return;
      }
      facts.forEach((f) => {
        const row = document.createElement("div");
        row.className = "memory-item";
        const body = document.createElement("div");
        body.className = "memory-body";
        const cat = document.createElement("span");
        cat.className = "memory-cat";
        cat.textContent = f.category || "catatan";
        const txt = document.createElement("span");
        txt.className = "memory-text";
        txt.textContent = f.content || "";
        body.appendChild(cat);
        body.appendChild(txt);

        const del = document.createElement("button");
        del.className = "memory-del";
        del.title = "Hapus memori ini";
        del.innerHTML = "&times;";
        del.addEventListener("click", async () => {
          await fetch(`${API_BASE}/api/memories/${encodeURIComponent(f.id)}`, { method: "DELETE" });
          settingsStatus.textContent = "Memori dihapus.";
          loadMemories();
        });

        row.appendChild(body);
        row.appendChild(del);
        box.appendChild(row);
      });
    } catch (_) {
      box.innerHTML = `<div class="hint">Gagal memuat memori.</div>`;
    }
  }

  document.getElementById("btn-save-mem-name").addEventListener("click", async () => {
    const user_name = document.getElementById("mem-user-name").value.trim();
    await fetch(`${API_BASE}/api/memories`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_name }),
    });
    settingsStatus.textContent = user_name ? `Nama '${user_name}' diingat!` : "Nama dikosongkan.";
    loadMemories();
  });

  document.getElementById("btn-add-memory").addEventListener("click", async () => {
    const input = document.getElementById("mem-new-fact");
    const cat = document.getElementById("mem-new-cat").value;
    const content = input.value.trim();
    if (!content) return;
    await fetch(`${API_BASE}/api/memories`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content, category: cat }),
    });
    input.value = "";
    settingsStatus.textContent = "Memori baru disimpan!";
    loadMemories();
  });

  document.getElementById("btn-clear-memories").addEventListener("click", async () => {
    await fetch(`${API_BASE}/api/memories`, { method: "DELETE" });
    settingsStatus.textContent = "Semua memori jangka panjang dihapus.";
    loadMemories();
  });

  document.getElementById("btn-clear-history").addEventListener("click", async () => {
    await fetch(`${API_BASE}/api/history`, { method: "DELETE" });
    settingsStatus.textContent = "Riwayat obrolan dihapus.";
  });

  // --- Roblox Piano Auto-Player Panel ---
  const pianoSongSelect = document.getElementById("piano-song-select");
  const pianoSpeedInput = document.getElementById("piano-speed");
  const pianoSpeedLabel = document.getElementById("piano-speed-label");
  const pianoCustomSheet = document.getElementById("piano-custom-sheet");
  const pianoMidiPath = document.getElementById("piano-midi-path");
  const pianoStatusText = document.getElementById("piano-status-text");

  pianoSpeedInput?.addEventListener("input", () => {
    pianoSpeedLabel.textContent = `${parseFloat(pianoSpeedInput.value).toFixed(2)}x`;
  });

  async function loadPianoPanel() {
    try {
      const [sr, st] = await Promise.all([
        fetch(`${API_BASE}/api/piano/songs`),
        fetch(`${API_BASE}/api/piano/status`),
      ]);
      const sd = await sr.json();
      const std = await st.json();
      if (pianoSongSelect && Array.isArray(sd.songs)) {
        const prev = pianoSongSelect.value;
        pianoSongSelect.innerHTML = "";
        sd.songs.forEach((s) => {
          const opt = document.createElement("option");
          opt.value = s.id;
          opt.textContent = `${s.title} (~${s.duration_sec}s)`;
          pianoSongSelect.appendChild(opt);
        });
        if (prev && sd.songs.some((s) => s.id === prev)) pianoSongSelect.value = prev;
      }
      if (pianoStatusText && std.message) {
        const tag = std.roblox_detected ? "[Roblox terdeteksi] " : "";
        pianoStatusText.textContent = `${tag}${std.message}`;
      }
    } catch (_) {
      if (pianoStatusText) pianoStatusText.textContent = "Status piano belum tersedia.";
    }
  }

  document.getElementById("btn-piano-play")?.addEventListener("click", async () => {
    const song = pianoSongSelect?.value || "fur_elise";
    const sheet = pianoCustomSheet?.value.trim() || "";
    const midi_path = pianoMidiPath?.value.trim() || "";
    const speed = parseFloat(pianoSpeedInput?.value || "1.0") || 1.0;
    try {
      if (pianoStatusText) pianoStatusText.textContent = "Menyiapkan piano Roblox...";
      const r = await fetch(`${API_BASE}/api/piano/play`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ song, sheet, midi_path, speed, countdown: 2.5, auto_focus: true }),
      });
      const d = await r.json();
      if (!r.ok || !d.ok) {
        if (pianoStatusText) pianoStatusText.textContent = d.detail || d.error || "Gagal memutar piano.";
        return;
      }
      if (pianoStatusText) pianoStatusText.textContent = d.message || "Memainkan piano...";
      settingsStatus.textContent = `Piano dimulai: ${d.title}`;
      engine?.setEmotion("happy", 3500);
      showBubble(d.message, "action", [`Main piano: ${d.title}`], "", 6000);
    } catch (_) {
      if (pianoStatusText) pianoStatusText.textContent = "Gagal menghubungi server backend.";
    }
  });

  document.getElementById("btn-piano-stop")?.addEventListener("click", async () => {
    try {
      const r = await fetch(`${API_BASE}/api/piano/stop`, { method: "POST" });
      const d = await r.json();
      if (pianoStatusText) pianoStatusText.textContent = d.message || "Dihentikan.";
      settingsStatus.textContent = "Piano dihentikan.";
    } catch (_) {
      if (pianoStatusText) pianoStatusText.textContent = "Gagal menghentikan piano.";
    }
  });

  async function openSettings() {
    posePopover.classList.add("hidden");
    poseBtn.classList.remove("active");
    settingsModal.classList.remove("hidden");
    settingsStatus.textContent = "";
    if (desktop) desktop.setIgnoreMouseEvents(false);

    try {
      const r = await fetch(`${API_BASE}/api/config`);
      currentConfig = await r.json();
      providerSelect.value = currentConfig.provider || "gemini";
      const pmEl = document.getElementById("cfg-personality-mode");
      if (pmEl) pmEl.value = currentConfig.personality_mode || "onee_san";
      updateProviderVisibility();

      document.getElementById("gemini-key-status").textContent = currentConfig.gemini_api_key_set ? "(tersimpan)" : "(belum diisi)";
      document.getElementById("cfg-gemini-key").value = "";
      const gm = currentConfig.gemini_model || "gemini-3.8-flash";
      geminiModelInput.value = gm;
      syncGeminiSelect(gm);

      document.getElementById("cfg-ollama-url").value = currentConfig.ollama_url || "http://127.0.0.1:11434";
      refreshOllamaModels();

      document.getElementById("ninerouter-key-status").textContent = currentConfig.ninerouter_api_key_set ? "(tersimpan)" : "(opsional)";
      document.getElementById("cfg-ninerouter-url").value = currentConfig.ninerouter_url || "http://127.0.0.1:20128/v1";
      document.getElementById("cfg-ninerouter-key").value = "";
      const nrm = currentConfig.ninerouter_model || "";
      nrModelInput.value = nrm;
      syncNineRouterSelect(nrm);
      refreshNineRouterModels();

      document.getElementById("openai-key-status").textContent = currentConfig.openai_api_key_set ? "(tersimpan)" : "(belum diisi)";
      document.getElementById("cfg-openai-url").value = currentConfig.openai_base_url || "https://api.openai.com/v1";
      document.getElementById("cfg-openai-key").value = "";
      document.getElementById("cfg-openai-model").value = currentConfig.openai_model || "gpt-4o-mini";

      document.getElementById("cfg-tts-enabled").checked = Boolean(currentConfig.tts_enabled);
      if (ttsProviderSelect) ttsProviderSelect.value = currentConfig.tts_provider || "edge";
      const nrTtsModelVal = currentConfig.ninerouter_tts_model || "gemini/gemini-3.1-flash-tts-preview";
      if (nrTtsInput) nrTtsInput.value = nrTtsModelVal;
      syncNineRouterTtsSelect(nrTtsModelVal);
      updateTtsProviderVisibility();
      refreshNineRouterTtsModels();
      document.getElementById("cfg-speech-language").value = currentConfig.speech_language || "auto";
      document.getElementById("cfg-tts-voice").value = currentConfig.tts_voice || "en-US-EmmaMultilingualNeural";
      document.getElementById("cfg-tts-rate").value = currentConfig.tts_rate || "+0%";
      document.getElementById("cfg-tts-pitch").value = currentConfig.tts_pitch || "-2Hz";
      document.getElementById("cfg-tts-style-enabled").checked = Boolean(currentConfig.tts_style_enabled ?? true);
      document.getElementById("cfg-tts-style-preset").value = currentConfig.tts_style_preset || "akeno_learned";
      document.getElementById("cfg-rvc-enabled").checked = Boolean(currentConfig.rvc_enabled ?? true);
      const rp = Number(currentConfig.rvc_pitch_shift ?? 0);
      rvcPitchInput.value = rp;
      rvcPitchLabel.textContent = rp > 0 ? `+${rp}` : `${rp}`;
      const ri = Number(currentConfig.rvc_index_rate ?? 0.20);
      rvcIndexInput.value = ri;
      rvcIndexLabel.textContent = ri.toFixed(2);
      const rvcIdleSel = document.getElementById("cfg-rvc-idle-unload");
      if (rvcIdleSel) rvcIdleSel.value = String(currentConfig.rvc_idle_unload_sec ?? 180);
      const rvcPrewarmEl = document.getElementById("cfg-rvc-prewarm");
      if (rvcPrewarmEl) rvcPrewarmEl.checked = Boolean(currentConfig.rvc_prewarm_on_startup ?? false);
      document.getElementById("cfg-wake-enabled").checked = Boolean(currentConfig.wake_word_enabled);
      document.getElementById("cfg-wake-phrases").value = currentConfig.wake_word_phrases || "akeno, hey akeno, hai akeno, halo akeno";

      document.getElementById("cfg-allow-apps").checked = Boolean(currentConfig.allow_app_launch);
      document.getElementById("cfg-allow-sys").checked = Boolean(currentConfig.allow_system_control);
      document.getElementById("cfg-allow-vision").checked = Boolean(currentConfig.allow_screen_vision ?? true);
      document.getElementById("cfg-allow-terminal").checked = Boolean(currentConfig.allow_terminal_access ?? true);

      document.getElementById("cfg-always-on-top").checked = Boolean(currentConfig.always_on_top);
      const s = Number(currentConfig.character_scale || 1.0);
      scaleInput.value = s;
      scaleLabel.textContent = `${Math.round(s * 100)}%`;

      document.getElementById("cfg-telegram-enabled").checked = Boolean(currentConfig.telegram_enabled);
      document.getElementById("telegram-token-status").textContent = currentConfig.telegram_bot_token_set ? "(tersimpan)" : "(belum diisi)";
      document.getElementById("cfg-telegram-token").value = "";
      document.getElementById("cfg-telegram-chat-ids").value = currentConfig.telegram_allowed_chat_ids || "";
      document.getElementById("cfg-telegram-speak-laptop").checked = Boolean(currentConfig.telegram_speak_on_laptop ?? true);
      document.getElementById("cfg-telegram-auto-wake").checked = Boolean(currentConfig.telegram_auto_wake_ui ?? true);

      const ar = await fetch(`${API_BASE}/api/apps`);
      const ad = await ar.json();
      allApps = ad.apps || [];
      renderAppsList("");
      loadMemories();
      loadVoiceProfile();
      loadRvcStatus();
      loadPianoPanel();
      loadTelegramStatus();
    } catch (_) {
      settingsStatus.textContent = "Gagal memuat konfigurasi.";
    }
  }

  settingsBtn.addEventListener("click", openSettings);
  settingsClose.addEventListener("click", () => settingsModal.classList.add("hidden"));

  saveBtn.addEventListener("click", async () => {
    const payload = {
      provider: providerSelect.value,
      personality_mode: document.getElementById("cfg-personality-mode")?.value || "onee_san",
      gemini_model: document.getElementById("cfg-gemini-model").value.trim(),
      ninerouter_url: document.getElementById("cfg-ninerouter-url").value.trim() || "http://127.0.0.1:20128/v1",
      ninerouter_model: document.getElementById("cfg-ninerouter-model").value.trim(),
      ollama_url: document.getElementById("cfg-ollama-url").value.trim(),
      ollama_model: document.getElementById("cfg-ollama-model").value || currentConfig.ollama_model,
      openai_base_url: document.getElementById("cfg-openai-url").value.trim(),
      openai_model: document.getElementById("cfg-openai-model").value.trim(),
      tts_enabled: document.getElementById("cfg-tts-enabled").checked,
      tts_provider: ttsProviderSelect?.value || "edge",
      ninerouter_tts_model: nrTtsInput?.value.trim() || "gemini/gemini-3.1-flash-tts-preview",
      speech_language: document.getElementById("cfg-speech-language").value,
      tts_voice: document.getElementById("cfg-tts-voice").value,
      tts_rate: document.getElementById("cfg-tts-rate").value.trim(),
      tts_pitch: document.getElementById("cfg-tts-pitch").value.trim(),
      tts_style_enabled: document.getElementById("cfg-tts-style-enabled").checked,
      tts_style_preset: document.getElementById("cfg-tts-style-preset").value,
      rvc_enabled: document.getElementById("cfg-rvc-enabled").checked,
      rvc_pitch_shift: parseInt(rvcPitchInput.value, 10) || 0,
      rvc_index_rate: Number.isFinite(parseFloat(rvcIndexInput.value)) ? parseFloat(rvcIndexInput.value) : 0.20,
      rvc_idle_unload_sec: parseInt(document.getElementById("cfg-rvc-idle-unload")?.value ?? "180", 10),
      rvc_prewarm_on_startup: Boolean(document.getElementById("cfg-rvc-prewarm")?.checked),
      wake_word_enabled: document.getElementById("cfg-wake-enabled").checked,
      wake_word_phrases: document.getElementById("cfg-wake-phrases").value.trim(),
      allow_app_launch: document.getElementById("cfg-allow-apps").checked,
      allow_system_control: document.getElementById("cfg-allow-sys").checked,
      allow_screen_vision: document.getElementById("cfg-allow-vision").checked,
      allow_terminal_access: document.getElementById("cfg-allow-terminal").checked,
      always_on_top: document.getElementById("cfg-always-on-top").checked,
      character_scale: parseFloat(scaleInput.value),
      telegram_enabled: document.getElementById("cfg-telegram-enabled").checked,
      telegram_allowed_chat_ids: document.getElementById("cfg-telegram-chat-ids").value.trim(),
      telegram_speak_on_laptop: document.getElementById("cfg-telegram-speak-laptop").checked,
      telegram_auto_wake_ui: document.getElementById("cfg-telegram-auto-wake").checked,
    };
    const gk = document.getElementById("cfg-gemini-key").value.trim();
    if (gk) payload.gemini_api_key = gk;
    const ok = document.getElementById("cfg-openai-key").value.trim();
    if (ok) payload.openai_api_key = ok;
    const nrk = document.getElementById("cfg-ninerouter-key").value.trim();
    if (nrk) payload.ninerouter_api_key = nrk;
    const tgt = document.getElementById("cfg-telegram-token").value.trim();
    if (tgt) payload.telegram_bot_token = tgt;

    try {
      const r = await fetch(`${API_BASE}/api/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      currentConfig = await r.json();
      alwaysOnTop = Boolean(currentConfig.always_on_top);
      pinBtn.classList.toggle("active", alwaysOnTop);
      if (desktop) desktop.setAlwaysOnTop(alwaysOnTop);
      engine.setScale(currentConfig.character_scale || 1.0);
      toggleWakeWord(Boolean(currentConfig.wake_word_enabled));
      loadTelegramStatus();
      settingsStatus.textContent = "Pengaturan tersimpan!";
      setTimeout(() => settingsModal.classList.add("hidden"), 650);
    } catch (_) {
      settingsStatus.textContent = "Gagal menyimpan pengaturan.";
    }
  });

  // --- Telegram Remote Bridge UI + Real-time Desktop SSE ---
  const telegramStatusText = document.getElementById("telegram-status-text");

  async function loadTelegramStatus() {
    if (!telegramStatusText) return;
    try {
      const r = await fetch(`${API_BASE}/api/telegram/status`);
      const d = await r.json();
      if (!d.ok) {
        telegramStatusText.textContent = "Gagal memuat status Telegram.";
        return;
      }
      const code = d.pairing_code || "------";
      if (!d.enabled) {
        telegramStatusText.textContent = `Nonaktif. Aktifkan toggle, simpan token, lalu kirim: /pair ${code}`;
      } else if (d.last_error) {
        telegramStatusText.textContent = `Error: ${d.last_error}`;
      } else if (d.connected) {
        const bot = d.bot_username ? `@${d.bot_username}` : "Bot";
        const pairInfo = d.paired_count > 0
          ? `Terkunci ke ${d.paired_count} pemilik (${d.paired_ids_preview})`
          : `Belum dipasangkan — kirim /pair ${code}`;
        telegramStatusText.textContent = `Online (${bot}) • ${pairInfo} • SSE: ${d.desktop_clients} client`;
      } else {
        telegramStatusText.textContent = `Menghubungkan ke Telegram... • Kode pair: /pair ${code}`;
      }
    } catch (_) {
      telegramStatusText.textContent = "Gagal menghubungi server status Telegram.";
    }
  }

  document.getElementById("btn-telegram-test")?.addEventListener("click", async () => {
    const typedToken = document.getElementById("cfg-telegram-token")?.value.trim() || "";
    if (telegramStatusText) telegramStatusText.textContent = "Memeriksa koneksi bot Telegram...";
    try {
      const r = await fetch(`${API_BASE}/api/telegram/test`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token: typedToken }),
      });
      const d = await r.json();
      if (!d.ok) {
        if (telegramStatusText) telegramStatusText.textContent = `Gagal: ${d.error || "Token tidak valid."}`;
        return;
      }
      const bot = d.username ? `@${d.username}` : (d.first_name || "Bot");
      const pingMsg = d.pinged ? "Pesan tes dikirim ke Telegram pemilik!" : `Kirim /pair ${d.pairing_code} di chat ${bot} untuk mengunci.`;
      if (telegramStatusText) telegramStatusText.textContent = `OK (${bot}) • ${pingMsg}`;
    } catch (_) {
      if (telegramStatusText) telegramStatusText.textContent = "Gagal menghubungi backend untuk tes Telegram.";
    }
  });

  document.getElementById("btn-telegram-new-code")?.addEventListener("click", async () => {
    try {
      const r = await fetch(`${API_BASE}/api/telegram/pairing-code`, { method: "POST" });
      const d = await r.json();
      if (d.ok && telegramStatusText) {
        telegramStatusText.textContent = `Kode pairing baru: /pair ${d.pairing_code} (kirim ke bot Telegram kamu).`;
      }
    } catch (_) {
      if (telegramStatusText) telegramStatusText.textContent = "Gagal membuat kode pairing baru.";
    }
  });

  let desktopEvents = null;
  function connectDesktopEvents() {
    if (desktopEvents) {
      try { desktopEvents.close(); } catch (_) {}
      desktopEvents = null;
    }
    try {
      const es = new EventSource(`${API_BASE}/api/events`);
      desktopEvents = es;

      es.addEventListener("window_show", () => {
        desktop?.showWindow?.();
        engine?.triggerBounce?.("wave", 2500);
      });

      es.addEventListener("window_hide", () => {
        engine?.stopSpeech?.();
        desktop?.minimizeWindow?.();
      });

      es.addEventListener("stop_all", () => {
        engine?.stopSpeech?.();
        engine?.setEmotion?.("neutral", 0);
        showBubble("Perintah dihentikan dari Telegram.", "neutral", [], "", 2800);
      });

      es.addEventListener("telegram_thinking", (ev) => {
        let d = {};
        try { d = JSON.parse(ev.data || "{}"); } catch (_) {}
        if (d.wake_ui) desktop?.showWindow?.();
        engine?.setEmotion?.("thinking", 0);
        showBubble("Akeno sedang memproses perintah dari Telegram...", "thinking", [], d.transcript || "", 0);
      });

      es.addEventListener("telegram_reply", (ev) => {
        let d = {};
        try { d = JSON.parse(ev.data || "{}"); } catch (_) {}
        abortDeferredTts();
        if (d.wake_ui) desktop?.showWindow?.();
        const emo = d.emotion || "neutral";
        showBubble(d.reply || "...", emo, d.actions || [], d.transcript || "", 18000, d.speech_text || "");
        engine?.setEmotion?.(emo, emo === "neutral" ? 0 : 4800);
        if (d.audio_base64) {
          engine?.playSpeechBase64?.(d.audio_base64, () => {
            if (engine.activeEmotion !== "neutral") {
              engine.setEmotion(engine.activeEmotion, 1600);
            }
          });
        }
      });

      es.onerror = () => {
        // Browser EventSource automatically retries with backoff
      };
    } catch (_) {}
  }

  // --- Boot Sequence ---
  async function init() {
    try {
      const [cfgResp, spriteResp] = await Promise.all([
        fetch(`${API_BASE}/api/config`),
        fetch(`${API_BASE}/api/sprites`),
      ]);
      currentConfig = await cfgResp.json();
      spriteManifest = await spriteResp.json();

      alwaysOnTop = Boolean(currentConfig.always_on_top ?? true);
      pinBtn.classList.toggle("active", alwaysOnTop);
      setCleanMode(Boolean(currentConfig.clean_mode), false);

      await mountAvatarEngine();
      connectDesktopEvents();

      if (currentConfig.wake_word_enabled && wakeListener) {
        wakeListener.start();
      }

      // Warm welcome wave personalized with long-term memory name if saved
      let userName = "";
      try {
        const mr = await fetch(`${API_BASE}/api/memories`);
        const md = await mr.json();
        userName = md.profile?.user_name || "";
      } catch (_) {}
      const greet = userName ? `Ara ara~ Selamat datang kembali, ${userName}!` : "Ara ara~ Halo!";
      engine.setEmotion("wave", 3500);
      showBubble(
        `${greet} Aku Akeno, asisten VTuber pribadimu. Tekan mikrofon atau ketik pesan untuk mengobrol, menyimpan memori, atau menyuruhku membuka aplikasi~`,
        "wave",
        [],
        "",
        10000
      );
    } catch (err) {
      showBubble("Menunggu server backend Akeno...", "thinking", [], "", 0);
    }
  }

  init();
})();
