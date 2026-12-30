/**
 * Canvas 2D VTuber sprite engine for Akeno (Nano Banana transparent PNGs).
 * Features:
 * - Breathing cycle & gentle sway + emotion-specific physics (angry huff, shy fidget, sad droop, happy bounce)
 * - Natural randomized blinking
 * - Cross-fade + spring pop transitions between poses
 * - Web Audio API AnalyserNode real-time RMS lip-sync
 * - Multi-gesture speaking choreography (5 procedural motion modes + alternating pose beats while talking)
 * - Crisp Anime Vector VFX overlay (shy blush, angry vein & steam, love hearts, sparkles, shock, gloom, ?)
 * - Accurate pixel alpha hit-testing for desktop click-through
 */
(function () {
  const EMOTION_TO_POSE = {
    neutral: "idle_closed",
    happy: "happy_cheer",
    wave: "wave_greet",
    thinking: "thinking",
    action: "action_launch",
    surprised: "surprised",
    listening: "listening",
    shy: "blush_avert",
    angry: "blush_counter",
    love: "blush_happy",
    sad: "blush_embarrassed",
    wink: "blush_bashful",
    sultry: "listening",
    blush_avert: "blush_avert",
    blush_red: "blush_red",
    blush_curt: "blush_curt",
    blush_bashful: "blush_bashful",
    blush_surprised: "blush_surprised",
    blush_embarrassed: "blush_embarrassed",
    blush_happy: "blush_happy",
    blush_nervous: "blush_nervous",
    blush_counter: "blush_counter",
  };

  const POSES_2D = [
    { id: "neutral", label: "Idle (Netral)", emotion: "neutral" },
    { id: "blush_avert", label: "Melengos Malu", emotion: "blush_avert" },
    { id: "blush_red", label: "Merah Padam", emotion: "blush_red" },
    { id: "blush_curt", label: "Ketus (Hmph!)", emotion: "blush_curt" },
    { id: "blush_bashful", label: "Tersipu Manis", emotion: "blush_bashful" },
    { id: "blush_surprised", label: "Kaget Salting", emotion: "blush_surprised" },
    { id: "blush_embarrassed", label: "Malu Berat", emotion: "blush_embarrassed" },
    { id: "blush_happy", label: "Senang Merona", emotion: "blush_happy" },
    { id: "blush_nervous", label: "Panik Salting", emotion: "blush_nervous" },
    { id: "blush_counter", label: "Marah Tsundere", emotion: "blush_counter" },
    { id: "happy", label: "Senang / Ceria", emotion: "happy" },
    { id: "surprised", label: "Terkejut", emotion: "surprised" },
    { id: "wave", label: "Melambai", emotion: "wave" },
    { id: "thinking", label: "Berpikir", emotion: "thinking" },
    { id: "action", label: "Menjalankan Aksi", emotion: "action" },
    { id: "listening", label: "Mendengarkan", emotion: "listening" },
    { id: "love", label: "Sayang / Manja", emotion: "love" },
    { id: "sultry", label: "Elegan (Ara~)", emotion: "sultry" },
  ];

  const SPEAKING_GESTURES = [
    "nod_affirm",
    "tilt_left",
    "tilt_right",
    "lean_close",
    "bounce_lively",
  ];

  const SPEAKING_ACCENT_POSES = {
    neutral: ["wave_greet", "listening", "thinking"],
    happy: ["happy_cheer", "blush_happy", "wave_greet"],
    love: ["blush_happy", "blush_bashful", "happy_cheer"],
    shy: ["blush_avert", "blush_bashful", "blush_red", "blush_embarrassed"],
    angry: ["blush_counter", "blush_curt", "action_launch"],
    surprised: ["blush_surprised", "surprised", "blush_nervous"],
    wave: ["wave_greet", "blush_happy", "happy_cheer"],
    action: ["action_launch", "blush_counter", "happy_cheer"],
    thinking: ["thinking", "blush_avert", "listening"],
    sad: ["blush_embarrassed", "blush_avert", "thinking"],
    wink: ["blush_bashful", "blush_happy", "wave_greet"],
    sultry: ["listening", "blush_bashful", "blush_happy"],
    listening: ["listening", "blush_avert", "wave_greet"],
    blush_avert: ["blush_avert", "blush_bashful", "blush_embarrassed"],
    blush_red: ["blush_red", "blush_nervous", "blush_avert"],
    blush_curt: ["blush_curt", "blush_counter", "blush_avert"],
    blush_bashful: ["blush_bashful", "blush_happy", "blush_avert"],
    blush_surprised: ["blush_surprised", "blush_nervous", "surprised"],
    blush_embarrassed: ["blush_embarrassed", "blush_red", "blush_avert"],
    blush_happy: ["blush_happy", "blush_bashful", "happy_cheer"],
    blush_nervous: ["blush_nervous", "blush_red", "blush_surprised"],
    blush_counter: ["blush_counter", "blush_curt", "blush_nervous"],
  };

  class HanaVTuberEngine {
    constructor(canvas, apiBaseUrl) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.apiBaseUrl = apiBaseUrl || "";
      this.images = new Map();
      this.hitBuffers = new Map();
      this.poses = [];

      // State
      this.activeEmotion = "neutral";
      this.overridePose = null;
      this.overrideEmotion = null;
      this.currentPoseId = "idle_closed";
      this.prevPoseId = null;
      this.transitionProgress = 1.0;
      this.popImpulse = 0;
      this.emotionStartAt = performance.now();

      // VFX smooth fade
      this.vfxEmotion = "neutral";
      this.vfxAlpha = 0;

      // Timing
      this.startTime = performance.now();
      this.lastFrameTime = this.startTime;
      this.nextBlinkAt = this.startTime + 2600 + Math.random() * 2400;
      this.blinkUntil = 0;
      this.poseRevertAt = 0;

      // Speaking multi-gesture choreographer
      this.speechStartAt = 0;
      this.speechGestureIdx = 0;
      this.speechGestureUntil = 0;
      this.speechBeatAccentUntil = 0;
      this.speechNextAccentAt = 0;
      this.speechAccentPose = null;
      this.speechAccentCursor = 0;
      this.motionSmooth = { x: 0, y: 0, rot: 0, scaleX: 1, scaleY: 1 };

      // Audio / Lip-sync
      this.isSpeaking = false;
      this.audioVolume = 0;
      this.audioCtx = null;
      this.analyser = null;
      this.analyserData = null;
      this.currentAudio = null;
      this.currentSource = null;
      this.currentBlobUrl = null;
      this.talkMouthPhase = "closed";

      // Unlock Web Audio context on first user gesture
      const unlockAudio = () => {
        if (!this.audioCtx) {
          const AC = window.AudioContext || window.webkitAudioContext;
          if (AC) this.audioCtx = new AC();
        }
        if (this.audioCtx && this.audioCtx.state === "suspended") {
          this.audioCtx.resume().catch(() => {});
        }
      };
      window.addEventListener("pointerdown", unlockAudio, { passive: true });
      window.addEventListener("keydown", unlockAudio, { passive: true });

      // Hit-test cache (last rendered draw transform)
      this.lastDrawRect = { x: 0, y: 0, w: 0, h: 0 };
      this.scale = 1.0;

      this._rafId = null;
      this._resizeCanvas();
      window.addEventListener("resize", () => this._resizeCanvas());
    }

    _resizeCanvas() {
      const rect = this.canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(rect.width * dpr));
      const h = Math.max(1, Math.round(rect.height * dpr));
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
      }
      this.dpr = dpr;
    }

    async loadSprites(manifest) {
      this.poses = manifest?.poses || [];
      const promises = this.poses.map(
        (pose) =>
          new Promise((resolve) => {
            const img = new Image();
            img.crossOrigin = "anonymous";
            img.onload = () => {
              this.images.set(pose.id, img);
              // Build downsampled alpha hit buffer (128x128) for fast hit-testing
              const off = document.createElement("canvas");
              off.width = 128;
              off.height = 128;
              const octx = off.getContext("2d", { willReadFrequently: true });
              octx.drawImage(img, 0, 0, 128, 128);
              this.hitBuffers.set(pose.id, octx.getImageData(0, 0, 128, 128).data);
              resolve();
            };
            img.onerror = () => resolve();
            img.src = `${this.apiBaseUrl}${pose.file}?v=${Date.now()}`;
          })
      );
      await Promise.all(promises);
      if (this.images.size > 0 && !this.images.has(this.currentPoseId)) {
        this.currentPoseId = this.images.keys().next().value;
      }
    }

    setScale(scale) {
      this.scale = Math.max(0.7, Math.min(1.4, Number(scale) || 1.0));
    }

    setEmotion(emotion, holdMs = 4500) {
      const safe = EMOTION_TO_POSE[emotion] ? emotion : "neutral";
      if (safe !== this.activeEmotion) {
        this.emotionStartAt = performance.now();
        this.popImpulse = Math.max(this.popImpulse, safe === "angry" || safe === "surprised" ? 0.95 : 0.65);
      }
      this.activeEmotion = safe;
      this.overridePose = null;
      this.overrideEmotion = null;
      const target = EMOTION_TO_POSE[safe];
      this._switchTo(this.images.has(target) ? target : "idle_closed");
      if (safe !== "neutral" && safe !== "listening" && holdMs > 0) {
        this.poseRevertAt = performance.now() + holdMs;
      } else {
        this.poseRevertAt = 0;
      }
    }

    setPoseOverride(poseOrEmotionId, holdMs = 0) {
      if (EMOTION_TO_POSE[poseOrEmotionId]) {
        this.overrideEmotion = poseOrEmotionId;
        this.overridePose = null;
        if (poseOrEmotionId !== this.activeEmotion) {
          this.emotionStartAt = performance.now();
          this.popImpulse = Math.max(this.popImpulse, 0.8);
        }
        this.activeEmotion = poseOrEmotionId;
        const target = EMOTION_TO_POSE[poseOrEmotionId];
        this._switchTo(this.images.has(target) ? target : "idle_closed");
        this.poseRevertAt = holdMs > 0 ? performance.now() + holdMs : 0;
        return;
      }
      if (!this.images.has(poseOrEmotionId)) return;
      this.overridePose = poseOrEmotionId;
      this.overrideEmotion = null;
      this._switchTo(poseOrEmotionId);
      this.poseRevertAt = holdMs > 0 ? performance.now() + holdMs : 0;
    }

    clearPoseOverride() {
      this.overridePose = null;
      this.overrideEmotion = null;
      this.setEmotion("neutral", 0);
    }

    triggerBounce(emotion = "wave", holdMs = 2200) {
      this.popImpulse = 1.0;
      if (emotion) this.setEmotion(emotion, holdMs);
    }

    _beginSpeechChoreography() {
      const now = performance.now();
      this.speechStartAt = now;
      this.speechGestureIdx = Math.floor(Math.random() * SPEAKING_GESTURES.length);
      this.speechGestureUntil = now + 1700 + Math.random() * 700;
      this.speechBeatAccentUntil = 0;
      this.speechNextAccentAt = now + 1850 + Math.random() * 900;
      this.speechAccentPose = null;
      this.speechAccentCursor = 0;
    }

    _updateSpeakingGesture(now) {
      if (!this.isSpeaking) return "none";
      if (!this.speechStartAt) this._beginSpeechChoreography();

      if (now >= this.speechGestureUntil) {
        let next = Math.floor(Math.random() * SPEAKING_GESTURES.length);
        if (next === this.speechGestureIdx) {
          next = (next + 1) % SPEAKING_GESTURES.length;
        }
        this.speechGestureIdx = next;
        this.speechGestureUntil = now + 1600 + Math.random() * 900;
      }
      return SPEAKING_GESTURES[this.speechGestureIdx];
    }

    _switchTo(poseId) {
      if (poseId === this.currentPoseId) return;
      this.prevPoseId = this.currentPoseId;
      this.currentPoseId = poseId;
      this.transitionProgress = 0.0;
      const isFast =
        poseId === "idle_blink" ||
        this.prevPoseId === "idle_blink" ||
        poseId.startsWith("talk_") ||
        (this.prevPoseId && this.prevPoseId.startsWith("talk_"));
      if (!isFast) {
        this.popImpulse = Math.max(this.popImpulse, 0.55);
      }
    }

    async playSpeechBase64(base64Mp3, onEnd) {
      this.stopSpeech();
      if (!base64Mp3) {
        if (onEnd) onEnd();
        return;
      }

      // Decode base64 MP3 to raw bytes once
      let bytes;
      try {
        const binary = atob(base64Mp3);
        bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) {
          bytes[i] = binary.charCodeAt(i);
        }
      } catch (err) {
        console.warn("[VTuber] Base64 decode failed:", err);
        if (onEnd) onEnd();
        return;
      }

      const finish = () => {
        this.isSpeaking = false;
        this.audioVolume = 0;
        this.speechStartAt = 0;
        this.speechAccentPose = null;
        this.speechBeatAccentUntil = 0;
        this.currentSource = null;
        this.currentAudio = null;
        if (this.currentBlobUrl) {
          try {
            URL.revokeObjectURL(this.currentBlobUrl);
          } catch (_) {}
          this.currentBlobUrl = null;
        }
        if (onEnd) onEnd();
      };

      // Primary: Web Audio API decodeAudioData + AudioBufferSourceNode (immune to data: URI CORS silence)
      try {
        if (!this.audioCtx) {
          const AC = window.AudioContext || window.webkitAudioContext;
          if (AC) this.audioCtx = new AC();
        }
        if (this.audioCtx) {
          if (this.audioCtx.state === "suspended") {
            await this.audioCtx.resume().catch(() => {});
          }
          if (this.audioCtx.state === "running") {
            const decoded = await this.audioCtx.decodeAudioData(bytes.buffer.slice(0));
            const source = this.audioCtx.createBufferSource();
            source.buffer = decoded;
            this.analyser = this.audioCtx.createAnalyser();
            this.analyser.fftSize = 256;
            this.analyserData = new Uint8Array(this.analyser.frequencyBinCount);
            source.connect(this.analyser);
            this.analyser.connect(this.audioCtx.destination);
            this.currentSource = source;
            this.isSpeaking = true;
            this._beginSpeechChoreography();
            source.onended = () => {
              if (this.currentSource === source) finish();
            };
            source.start(0);
            return;
          }
        }
      } catch (err) {
        console.warn("[VTuber] WebAudio decode failed, falling back to Blob Audio:", err);
      }

      // Fallback: plain Blob URL HTMLAudioElement (no crossOrigin!)
      try {
        const isWav =
          bytes.length >= 12 &&
          bytes[0] === 0x52 &&
          bytes[1] === 0x49 &&
          bytes[2] === 0x46 &&
          bytes[3] === 0x46;
        const blob = new Blob([bytes], { type: isWav ? "audio/wav" : "audio/mpeg" });
        const url = URL.createObjectURL(blob);
        this.currentBlobUrl = url;
        const audio = new Audio(url);
        audio.volume = 1.0;
        this.currentAudio = audio;
        this.isSpeaking = true;
        this._beginSpeechChoreography();
        audio.addEventListener("ended", finish, { once: true });
        audio.addEventListener("error", finish, { once: true });
        await audio.play();
      } catch (err) {
        console.warn("[VTuber] Audio fallback play failed:", err);
        finish();
      }
    }

    stopSpeech() {
      if (this.currentSource) {
        try {
          this.currentSource.onended = null;
          this.currentSource.stop();
          this.currentSource.disconnect();
        } catch (_) {}
        this.currentSource = null;
      }
      if (this.currentAudio) {
        try {
          this.currentAudio.pause();
          this.currentAudio.src = "";
        } catch (_) {}
        this.currentAudio = null;
      }
      if (this.currentBlobUrl) {
        try {
          URL.revokeObjectURL(this.currentBlobUrl);
        } catch (_) {}
        this.currentBlobUrl = null;
      }
      this.isSpeaking = false;
      this.audioVolume = 0;
      this.speechStartAt = 0;
      this.speechAccentPose = null;
      this.speechBeatAccentUntil = 0;
    }

    _updateAudioVolume() {
      if (!this.isSpeaking) {
        this.audioVolume *= 0.78;
        return;
      }
      if (!this.analyser || !this.analyserData) {
        // Gentle fallback cadence when using HTMLAudioElement without AnalyserNode
        const pulse = 0.25 + 0.22 * Math.abs(Math.sin(performance.now() / 135));
        this.audioVolume = this.audioVolume * 0.6 + pulse * 0.4;
        return;
      }
      this.analyser.getByteTimeDomainData(this.analyserData);
      let sum = 0;
      for (let i = 0; i < this.analyserData.length; i++) {
        const v = (this.analyserData[i] - 128) / 128;
        sum += v * v;
      }
      const rms = Math.sqrt(sum / this.analyserData.length);
      this.audioVolume = this.audioVolume * 0.45 + Math.min(1, rms * 4.5) * 0.55;
    }

    _pickFramePose(now) {
      if (this.overridePose && this.images.has(this.overridePose)) {
        return this.overridePose;
      }

      if (this.poseRevertAt && now > this.poseRevertAt && !this.isSpeaking) {
        this.poseRevertAt = 0;
        this.overrideEmotion = null;
        this.activeEmotion = "neutral";
      }

      // Dynamic speaking choreography: signature opening pose -> live lip-sync + periodic multi-pose accent beats!
      if (this.isSpeaking && !this.overridePose) {
        const elapsed = this.speechStartAt ? now - this.speechStartAt : 1000;
        const emo = this.activeEmotion || "neutral";

        // 1. Show emotion's signature opening pose for the first 750ms
        if (emo !== "neutral" && elapsed < 750) {
          const openPose = EMOTION_TO_POSE[emo];
          if (openPose && this.images.has(openPose)) return openPose;
        }

        // 2. Periodically trigger expressive accent pose beats (650–900ms) every 2.2–3.4s on vocal peaks
        if (now < this.speechBeatAccentUntil && this.speechAccentPose && this.images.has(this.speechAccentPose)) {
          return this.speechAccentPose;
        }
        if (now >= this.speechNextAccentAt && this.audioVolume > 0.14) {
          const pool = (SPEAKING_ACCENT_POSES[emo] || SPEAKING_ACCENT_POSES.neutral).filter((p) => this.images.has(p));
          if (pool.length > 0) {
            this.speechAccentPose = pool[this.speechAccentCursor % pool.length];
            this.speechAccentCursor += 1;
            this.speechBeatAccentUntil = now + 650 + Math.random() * 260;
            this.speechNextAccentAt = now + 2200 + Math.random() * 1200;
            return this.speechAccentPose;
          }
        }

        // 3. Real-time RMS lip-sync continuously while speaking (with VFX still overlaid!)
        if (this.audioVolume > 0.31 && this.images.has("talk_open")) {
          return "talk_open";
        }
        if (this.audioVolume > 0.10 && this.images.has("talk_half")) {
          return "talk_half";
        }
        return "idle_closed";
      }

      // Expressive pose when not speaking
      if (this.activeEmotion !== "neutral") {
        const p = EMOTION_TO_POSE[this.activeEmotion];
        if (this.images.has(p)) return p;
      }

      // Natural blinking on idle_closed
      if (now >= this.nextBlinkAt) {
        this.blinkUntil = now + 135;
        this.nextBlinkAt = now + 2800 + Math.random() * 2900;
      }
      if (now < this.blinkUntil && this.images.has("idle_blink")) {
        return "idle_blink";
      }

      return "idle_closed";
    }

    isPointOverCharacter(clientX, clientY) {
      const rect = this.canvas.getBoundingClientRect();
      const x = (clientX - rect.left) * this.dpr;
      const y = (clientY - rect.top) * this.dpr;
      const dr = this.lastDrawRect;
      if (x < dr.x || y < dr.y || x >= dr.x + dr.w || y >= dr.y + dr.h) {
        return false;
      }
      const buf = this.hitBuffers.get(this.currentPoseId) || this.hitBuffers.get("idle_closed");
      if (!buf) return false;
      const nx = Math.max(0, Math.min(127, Math.floor(((x - dr.x) / dr.w) * 128)));
      const ny = Math.max(0, Math.min(127, Math.floor(((y - dr.y) / dr.h) * 128)));
      const alpha = buf[(ny * 128 + nx) * 4 + 3];
      return alpha > 24;
    }

    start() {
      if (this._rafId) return;
      const tick = (now) => {
        this._render(now);
        this._rafId = requestAnimationFrame(tick);
      };
      this._rafId = requestAnimationFrame(tick);
    }

    _computeProceduralMotion(t, now) {
      const emo = this.activeEmotion || "neutral";
      const dpr = this.dpr;
      const vol = this.audioVolume;
      const gesture = this._updateSpeakingGesture(now);

      // Base breathing (sad is slower & smaller; happy/love buoyant)
      const breathRate = emo === "sad" ? 1.45 : emo === "angry" ? 3.2 : 2.15;
      const breathAmp = emo === "sad" ? 2.6 : emo === "angry" ? 4.4 : 3.8;
      let tx = Math.sin(t * 0.95) * 2.5 * dpr;
      let ty = Math.sin(t * breathRate) * breathAmp * dpr;
      let trot = Math.sin(t * 0.95) * 0.012;
      let tsx = 1.0;
      let tsy = 1.0 + Math.sin(t * breathRate) * 0.011;

      // Emotion-specific idle/active body physics
      if (emo === "angry" || emo === "blush_counter") {
        const age = (now - this.emotionStartAt) / 1000;
        const decay = Math.max(0.22, Math.exp(-age * 0.9));
        tx += Math.sin(t * 28.0) * 1.9 * dpr * decay;
        ty -= 2.5 * dpr;
        tsx += 0.012;
        tsy += 0.015;
        trot += Math.sin(t * 5.2) * 0.014;
      } else if (emo === "blush_nervous") {
        tx += Math.sin(t * 16.0) * 2.2 * dpr;
        trot += Math.sin(t * 6.0) * 0.018;
      } else if (emo === "shy" || emo === "blush_avert" || emo === "blush_red" || emo === "blush_bashful" || emo === "blush_curt") {
        tx += Math.sin(t * 2.6) * 4.5 * dpr;
        trot += Math.sin(t * 2.6) * 0.026;
        ty += 2.0 * dpr;
      } else if (emo === "sad" || emo === "blush_embarrassed") {
        ty += 6.5 * dpr;
        trot += Math.sin(t * 0.7) * 0.018 - 0.012;
        tsy -= 0.012;
      } else if (emo === "happy" || emo === "love" || emo === "blush_happy") {
        ty -= Math.abs(Math.sin(t * 4.2)) * 4.5 * dpr;
        trot += Math.sin(t * 2.2) * 0.022;
      } else if (emo === "surprised" || emo === "blush_surprised") {
        const age = (now - this.emotionStartAt) / 1000;
        const jolt = Math.exp(-age * 4.5);
        ty -= jolt * 10.0 * dpr;
        tsx += jolt * 0.025;
        tsy += jolt * 0.032;
      }

      // 5 distinct speaking choreography gestures cycling smoothly while talking
      if (this.isSpeaking) {
        if (gesture === "nod_affirm") {
          ty += Math.abs(Math.sin(t * 9.5)) * (4.0 + vol * 9.0) * dpr;
          tsy += Math.sin(t * 9.5) * vol * 0.012;
        } else if (gesture === "tilt_left") {
          trot -= 0.052 + Math.sin(t * 3.8) * vol * 0.018;
          tx -= 7.0 * dpr;
        } else if (gesture === "tilt_right") {
          trot += 0.052 + Math.sin(t * 3.8) * vol * 0.018;
          tx += 7.0 * dpr;
        } else if (gesture === "lean_close") {
          tsx += 0.028 + vol * 0.010;
          tsy += 0.028 + vol * 0.010;
          ty -= 3.5 * dpr;
          trot += Math.sin(t * 2.4) * 0.02;
        } else if (gesture === "bounce_lively") {
          ty -= Math.abs(Math.sin(t * 13.5)) * (3.5 + vol * 8.5) * dpr;
          trot += Math.sin(t * 6.8) * (0.015 + vol * 0.022);
          tsx += vol * 0.012;
        }
      }

      return { x: tx, y: ty, rot: trot, scaleX: tsx, scaleY: tsy };
    }

    _render(now) {
      const dt = Math.min(0.05, (now - this.lastFrameTime) / 1000);
      this.lastFrameTime = now;
      const t = (now - this.startTime) / 1000;

      this._updateAudioVolume();

      const desired = this._pickFramePose(now);
      if (desired !== this.currentPoseId) {
        this._switchTo(desired);
      }

      // Smooth VFX fade in/out across emotion changes
      const targetVfxEmo = this.overridePose && !this.overrideEmotion ? "neutral" : this.activeEmotion;
      if (targetVfxEmo !== "neutral") {
        if (this.vfxEmotion !== targetVfxEmo) {
          this.vfxEmotion = targetVfxEmo;
          this.vfxAlpha = Math.max(0.12, this.vfxAlpha * 0.45);
        }
        this.vfxAlpha = Math.min(1.0, this.vfxAlpha + dt * 4.5);
      } else {
        this.vfxAlpha = Math.max(0.0, this.vfxAlpha - dt * 3.5);
      }

      // Smooth cross-fade (fast for lip-sync/blink, gentle for pose switches)
      const isFastSwap =
        this.currentPoseId === "idle_blink" ||
        this.prevPoseId === "idle_blink" ||
        this.currentPoseId.startsWith("talk_") ||
        (this.prevPoseId && this.prevPoseId.startsWith("talk_"));
      const fadeSpeed = isFastSwap ? 18.0 : 7.5;
      this.transitionProgress = Math.min(1.0, this.transitionProgress + dt * fadeSpeed);
      this.popImpulse *= Math.pow(0.002, dt);

      const ctx = this.ctx;
      const cw = this.canvas.width;
      const ch = this.canvas.height;
      ctx.clearRect(0, 0, cw, ch);

      const curImg = this.images.get(this.currentPoseId);
      if (!curImg) {
        this._drawPlaceholder(ctx, cw, ch, t);
        return;
      }

      // Smooth procedural motion blending
      const tgt = this._computeProceduralMotion(t, now);
      const ms = this.motionSmooth;
      const k = Math.min(1.0, dt * 8.5);
      ms.x += (tgt.x - ms.x) * k;
      ms.y += (tgt.y - ms.y) * k;
      ms.rot += (tgt.rot - ms.rot) * k;
      ms.scaleX += (tgt.scaleX - ms.scaleX) * k;
      ms.scaleY += (tgt.scaleY - ms.scaleY) * k;

      const popScale = 1 + this.popImpulse * 0.032;
      const baseSize = Math.min(cw * 0.94, ch * 0.96) * Math.min(1.08, this.scale);
      const drawW = baseSize * ms.scaleX * popScale;
      const drawH = baseSize * ms.scaleY * popScale;
      const pivotX = cw / 2 + ms.x;
      const pivotY = ch - 2 * this.dpr + ms.y;

      this.lastDrawRect = {
        x: pivotX - drawW / 2,
        y: pivotY - drawH,
        w: drawW,
        h: drawH,
      };

      const drawLayer = (img, alpha) => {
        if (!img || alpha <= 0.01) return;
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.translate(pivotX, pivotY);
        ctx.rotate(ms.rot);
        ctx.drawImage(img, -drawW / 2, -drawH, drawW, drawH);
        ctx.restore();
      };

      if (this.transitionProgress < 1.0 && this.prevPoseId && this.images.has(this.prevPoseId)) {
        drawLayer(this.images.get(this.prevPoseId), 1.0 - this.transitionProgress);
        drawLayer(curImg, this.transitionProgress);
      } else {
        drawLayer(curImg, 1.0);
      }

      // Crisp anime facial & emotion VFX overlay locked to sprite transform
      if (this.vfxAlpha > 0.01 && this.vfxEmotion && this.vfxEmotion !== "neutral") {
        ctx.save();
        ctx.translate(pivotX, pivotY);
        ctx.rotate(ms.rot);
        this._drawEmotionVFX(ctx, drawW, drawH, t, this.vfxEmotion, this.vfxAlpha);
        ctx.restore();
      }
    }

    _drawCheekBlush(ctx, lx, ly, rx, ry, w, intensity = 1.0, hatch = true) {
      const rX = w * 0.036;
      const rY = w * 0.021;
      const drawSpot = (cx, cy) => {
        const g = ctx.createRadialGradient(cx, cy, rX * 0.08, cx, cy, rX);
        g.addColorStop(0, `rgba(255, 86, 128, ${0.52 * intensity})`);
        g.addColorStop(0.55, `rgba(255, 118, 152, ${0.26 * intensity})`);
        g.addColorStop(1, "rgba(255, 130, 165, 0)");
        ctx.save();
        ctx.translate(cx, cy);
        ctx.scale(1, rY / rX);
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(0, 0, rX, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        if (hatch) {
          ctx.save();
          ctx.strokeStyle = `rgba(245, 72, 112, ${0.72 * intensity})`;
          ctx.lineWidth = Math.max(1.2, w * 0.0042);
          ctx.lineCap = "round";
          for (let i = -1; i <= 1; i++) {
            const hx = cx + i * w * 0.012;
            const hy = cy;
            ctx.beginPath();
            ctx.moveTo(hx - w * 0.0045, hy + w * 0.0065);
            ctx.lineTo(hx + w * 0.0045, hy - w * 0.0065);
            ctx.stroke();
          }
          ctx.restore();
        }
      };
      drawSpot(lx, ly);
      drawSpot(rx, ry);
    }

    _drawHeart(ctx, x, y, size, color, alpha = 1.0) {
      ctx.save();
      ctx.globalAlpha *= alpha;
      ctx.translate(x, y);
      ctx.fillStyle = color;
      ctx.beginPath();
      const s = size * 0.5;
      ctx.moveTo(0, s * 0.9);
      ctx.bezierCurveTo(-s * 1.5, s * 0.1, -s * 1.35, -s * 1.05, 0, -s * 0.35);
      ctx.bezierCurveTo(s * 1.35, -s * 1.05, s * 1.5, s * 0.1, 0, s * 0.9);
      ctx.fill();
      ctx.restore();
    }

    _drawSparkle(ctx, x, y, size, color, alpha = 1.0) {
      ctx.save();
      ctx.globalAlpha *= alpha;
      ctx.translate(x, y);
      ctx.fillStyle = color;
      ctx.beginPath();
      const inner = size * 0.22;
      for (let i = 0; i < 8; i++) {
        const ang = (i * Math.PI) / 4;
        const rad = i % 2 === 0 ? size : inner;
        const px = Math.cos(ang) * rad;
        const py = Math.sin(ang) * rad;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    _drawSweatDrop(ctx, x, y, size, alpha = 1.0) {
      ctx.save();
      ctx.globalAlpha *= alpha;
      ctx.translate(x, y);
      const grad = ctx.createLinearGradient(0, -size, 0, size);
      grad.addColorStop(0, "rgba(220, 245, 255, 0.95)");
      grad.addColorStop(1, "rgba(92, 178, 242, 0.92)");
      ctx.fillStyle = grad;
      ctx.strokeStyle = "rgba(65, 130, 195, 0.85)";
      ctx.lineWidth = Math.max(1, size * 0.1);
      ctx.beginPath();
      ctx.moveTo(0, -size * 1.05);
      ctx.bezierCurveTo(size * 0.72, -size * 0.1, size * 0.68, size * 0.85, 0, size * 0.85);
      ctx.bezierCurveTo(-size * 0.68, size * 0.85, -size * 0.72, -size * 0.1, 0, -size * 1.05);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "rgba(255,255,255,0.85)";
      ctx.beginPath();
      ctx.ellipse(-size * 0.18, size * 0.18, size * 0.14, size * 0.24, -0.25, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    _drawAngerVein(ctx, x, y, size, t) {
      const pulse = 1 + Math.sin(t * 11.0) * 0.14;
      ctx.save();
      ctx.translate(x, y);
      ctx.scale(pulse, pulse);
      ctx.rotate(-0.18);
      const gap = size * 0.28;
      const arm = size * 0.88;
      const drawArms = (stroke, lw) => {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = lw;
        ctx.lineCap = "round";
        for (let i = 0; i < 4; i++) {
          ctx.save();
          ctx.rotate((i * Math.PI) / 2);
          ctx.beginPath();
          ctx.moveTo(gap, -arm * 0.55);
          ctx.quadraticCurveTo(gap * 0.9, -gap * 0.9, arm * 0.55, -gap);
          ctx.stroke();
          ctx.restore();
        }
      };
      drawArms("rgba(255, 255, 255, 0.92)", Math.max(3.5, size * 0.34));
      drawArms("#e52b3f", Math.max(1.8, size * 0.18));
      ctx.restore();
    }

    _drawMusicNote(ctx, x, y, size, color, alpha = 1.0) {
      ctx.save();
      ctx.globalAlpha *= alpha;
      ctx.translate(x, y);
      ctx.fillStyle = color;
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(1.6, size * 0.16);
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.ellipse(-size * 0.2, size * 0.35, size * 0.28, size * 0.2, -0.35, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(size * 0.04, size * 0.3);
      ctx.lineTo(size * 0.04, -size * 0.55);
      ctx.quadraticCurveTo(size * 0.45, -size * 0.42, size * 0.42, -size * 0.12);
      ctx.stroke();
      ctx.restore();
    }

    _drawEmotionVFX(ctx, drawW, drawH, t, emo, alpha) {
      // Exact face-measured coordinates from idle_closed.png
      const lcx = -0.068 * drawW;
      const rcx = 0.018 * drawW;
      const cy = -0.705 * drawH;
      const fcx = -0.026 * drawW;
      const fcy = -0.725 * drawH;
      const urx = 0.085 * drawW;
      const ury = -0.835 * drawH;
      const ulx = -0.135 * drawW;
      const uly = -0.825 * drawH;

      ctx.save();
      ctx.globalAlpha = alpha;
      const hasDrawnBlush = Boolean(this.currentPoseId && this.currentPoseId.startsWith("blush_"));

      if (emo === "shy" || emo === "blush_avert" || emo === "blush_red" || emo === "blush_bashful" || emo === "blush_embarrassed") {
        const pulse = 0.85 + Math.sin(t * 4.5) * 0.15;
        if (!hasDrawnBlush) {
          this._drawCheekBlush(ctx, lcx, cy, rcx, cy, drawW, pulse, true);
          const nb = ctx.createRadialGradient(fcx, cy + drawH * 0.004, 1, fcx, cy + drawH * 0.004, drawW * 0.055);
          nb.addColorStop(0, `rgba(255, 110, 145, ${0.22 * pulse})`);
          nb.addColorStop(1, "rgba(255, 110, 145, 0)");
          ctx.fillStyle = nb;
          ctx.beginPath();
          ctx.arc(fcx, cy + drawH * 0.004, drawW * 0.055, 0, Math.PI * 2);
          ctx.fill();
        }
        if (emo === "blush_bashful") {
          this._drawSparkle(ctx, urx + drawW * 0.025, ury, drawW * (0.02 + Math.sin(t * 5) * 0.005), "#ff9ec4", 0.9);
          this._drawHeart(ctx, ulx - drawW * 0.01, uly + drawH * 0.01, drawW * 0.022, "#ff8fab", 0.85);
        } else if (emo === "blush_red" || emo === "shy") {
          const slide = (t * 0.5) % 1;
          this._drawSweatDrop(ctx, urx - drawW * 0.018, ury + drawH * 0.048 + slide * drawH * 0.015, drawW * 0.014, 0.86);
        }
        if (emo === "blush_embarrassed") {
          ctx.strokeStyle = "rgba(112, 138, 210, 0.52)";
          ctx.lineWidth = Math.max(1.5, drawW * 0.0045);
          ctx.lineCap = "round";
          [ulx + drawW * 0.01, urx + drawW * 0.025].forEach((lx, i) => {
            const drift = ((t * 0.3 + i * 0.4) % 1) * drawH * 0.02;
            ctx.beginPath();
            ctx.moveTo(lx, ury - drawH * 0.02 + drift);
            ctx.lineTo(lx, ury + drawH * 0.04 + drift);
            ctx.stroke();
          });
        }
      } else if (emo === "blush_nervous") {
        if (!hasDrawnBlush) {
          this._drawCheekBlush(ctx, lcx, cy, rcx, cy, drawW, 0.95, true);
        }
        for (let i = 0; i < 2; i++) {
          const slide = (t * 0.85 + i * 0.45) % 1;
          this._drawSweatDrop(
            ctx,
            (i === 0 ? urx - drawW * 0.01 : ulx + drawW * 0.03),
            (i === 0 ? ury + drawH * 0.035 : uly + drawH * 0.05) + slide * drawH * 0.025,
            drawW * (i === 0 ? 0.018 : 0.014),
            0.92
          );
        }
      } else if (emo === "angry" || emo === "blush_counter" || emo === "blush_curt") {
        if (!hasDrawnBlush) {
          const fg = ctx.createLinearGradient(fcx, fcy - drawH * 0.11, fcx, fcy - drawH * 0.01);
          fg.addColorStop(0, "rgba(180, 20, 38, 0.34)");
          fg.addColorStop(1, "rgba(180, 20, 38, 0)");
          ctx.fillStyle = fg;
          ctx.beginPath();
          ctx.ellipse(fcx, fcy - drawH * 0.055, drawW * 0.088, drawH * 0.052, 0, 0, Math.PI * 2);
          ctx.fill();
          this._drawCheekBlush(ctx, lcx, cy, rcx, cy, drawW, 0.72, false);
        }
        if (emo !== "blush_curt") {
          this._drawAngerVein(ctx, urx, ury, drawW * 0.032, t);
        }
        for (let i = 0; i < 2; i++) {
          const p = (t * 1.15 + i * 0.5) % 1;
          const sx = (i === 0 ? ulx : urx + drawW * 0.032) + Math.sin(p * 6 + i) * drawW * 0.008;
          const sy = (i === 0 ? uly : ury) - p * drawH * 0.065;
          const r = drawW * (0.016 + p * 0.014);
          ctx.save();
          ctx.globalAlpha *= (1 - p) * 0.85;
          ctx.fillStyle = "rgba(255, 245, 245, 0.9)";
          ctx.strokeStyle = "rgba(215, 70, 82, 0.55)";
          ctx.lineWidth = Math.max(1, drawW * 0.0025);
          ctx.beginPath();
          ctx.arc(sx, sy, r, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.restore();
        }
      } else if (emo === "love") {
        if (!hasDrawnBlush) {
          this._drawCheekBlush(ctx, lcx, cy, rcx, cy, drawW, 0.92, true);
        }
        const colors = ["#ff5c8a", "#ff8fab", "#f43f5e", "#ffb3c6", "#ff4d7d"];
        for (let i = 0; i < 5; i++) {
          const p = (t * 0.48 + i * 0.2) % 1;
          const side = i % 2 === 0 ? -1 : 1;
          const baseX = fcx + side * drawW * (0.11 + (i % 3) * 0.035);
          const hx = baseX + Math.sin(p * Math.PI * 2 + i) * drawW * 0.018;
          const hy = fcy - drawH * 0.02 - p * drawH * 0.19;
          const ha = p < 0.2 ? p / 0.2 : p > 0.75 ? (1 - p) / 0.25 : 1;
          this._drawHeart(ctx, hx, hy, drawW * (0.024 + (i % 2) * 0.01), colors[i], ha * 0.92);
        }
      } else if (emo === "wink") {
        if (!hasDrawnBlush) {
          this._drawCheekBlush(ctx, lcx, cy, rcx, cy, drawW, 0.65, false);
        }
        const beat = 1 + Math.sin(t * 5.5) * 0.12;
        this._drawHeart(ctx, urx + drawW * 0.018, ury - drawH * 0.015, drawW * 0.034 * beat, "#ff6b9d", 0.95);
        this._drawSparkle(ctx, ulx - drawW * 0.01, uly + drawH * 0.01, drawW * (0.022 + Math.sin(t * 7) * 0.006), "#ffe28a", 0.95);
        this._drawSparkle(ctx, urx + drawW * 0.055, ury + drawH * 0.03, drawW * (0.018 + Math.cos(t * 6) * 0.005), "#ff9ec4", 0.9);
      } else if (emo === "sultry") {
        if (!hasDrawnBlush) {
          this._drawCheekBlush(ctx, lcx, cy, rcx, cy, drawW, 0.58, false);
        }
        const p = (t * 0.32) % 1;
        this._drawHeart(ctx, urx + drawW * 0.02, ury - p * drawH * 0.09, drawW * 0.026, "#e11d48", (1 - p) * 0.85);
        this._drawSparkle(ctx, ulx, uly + drawH * 0.02, drawW * (0.02 + Math.sin(t * 3.5) * 0.006), "#f6c8a8", 0.88);
        this._drawSparkle(ctx, urx + drawW * 0.045, ury + drawH * 0.05, drawW * (0.016 + Math.cos(t * 3.0) * 0.005), "#f9a8d4", 0.82);
      } else if (emo === "happy" || emo === "blush_happy") {
        if (!hasDrawnBlush) {
          this._drawCheekBlush(ctx, lcx, cy, rcx, cy, drawW, 0.52, false);
        }
        const pts = [
          [ulx - drawW * 0.01, uly + drawH * 0.01, 0.026, "#ffe066", 0],
          [urx + drawW * 0.02, ury - drawH * 0.01, 0.028, "#ff99c8", 1.5],
          [ulx + drawW * 0.01, uly - drawH * 0.06, 0.019, "#ffffff", 3.1],
          [urx + drawW * 0.055, ury + drawH * 0.05, 0.022, "#ffd166", 4.4],
        ];
        pts.forEach(([sx, sy, s, col, ph]) => {
          const tw = 0.72 + Math.sin(t * 6.0 + ph) * 0.28;
          this._drawSparkle(ctx, sx, sy, drawW * s * tw, col, tw);
        });
        for (let i = 0; i < 2; i++) {
          const p = (t * 0.52 + i * 0.5) % 1;
          const nx = (i === 0 ? urx + drawW * 0.03 : ulx - drawW * 0.025) + Math.sin(p * 5 + i) * drawW * 0.014;
          const ny = (i === 0 ? ury : uly) - p * drawH * 0.11;
          this._drawMusicNote(ctx, nx, ny, drawW * 0.03, i === 0 ? "#ff8fab" : "#ffd166", (1 - p) * 0.9);
        }
      } else if (emo === "surprised" || emo === "blush_surprised") {
        // Sharp radial shock burst at upper-right
        const burst = 0.85 + Math.sin(t * 14) * 0.15;
        ctx.save();
        ctx.translate(urx + drawW * 0.015, ury - drawH * 0.015);
        ctx.strokeStyle = "rgba(255, 224, 102, 0.96)";
        ctx.lineWidth = Math.max(2, drawW * 0.0065);
        ctx.lineCap = "round";
        const angles = [-0.95, -0.45, 0.05, 0.52];
        angles.forEach((ang, i) => {
          const r0 = drawW * 0.018;
          const r1 = drawW * (i % 2 === 0 ? 0.068 : 0.052) * burst;
          ctx.beginPath();
          ctx.moveTo(Math.cos(ang) * r0, Math.sin(ang) * r0);
          ctx.lineTo(Math.cos(ang) * r1, Math.sin(ang) * r1);
          ctx.stroke();
        });
        ctx.restore();
        const slide = (t * 0.7) % 1;
        this._drawSweatDrop(ctx, ulx + drawW * 0.035, uly + drawH * 0.055 + slide * drawH * 0.02, drawW * 0.019, 0.92);
      } else if (emo === "thinking") {
        // 3 animated thought dots + sleek vector '?'
        for (let i = 0; i < 3; i++) {
          const by = Math.sin(t * 4.2 - i * 0.7) * drawH * 0.008;
          ctx.fillStyle = "rgba(180, 210, 255, 0.9)";
          ctx.beginPath();
          ctx.arc(urx - drawW * 0.01 + i * drawW * 0.018, ury + drawH * 0.03 - i * drawH * 0.015 + by, drawW * (0.0055 + i * 0.0018), 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.save();
        const qy = Math.sin(t * 3.0) * drawH * 0.008;
        ctx.translate(urx + drawW * 0.052, ury - drawH * 0.032 + qy);
        ctx.strokeStyle = "#93c5fd";
        ctx.lineWidth = Math.max(2.4, drawW * 0.0085);
        ctx.lineCap = "round";
        const qs = drawW * 0.022;
        ctx.beginPath();
        ctx.arc(0, -qs * 0.55, qs * 0.52, Math.PI * 1.05, Math.PI * 0.18, false);
        ctx.quadraticCurveTo(qs * 0.18, qs * 0.15, 0, qs * 0.35);
        ctx.stroke();
        ctx.fillStyle = "#93c5fd";
        ctx.beginPath();
        ctx.arc(0, qs * 0.78, qs * 0.16, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      } else if (emo === "sad") {
        // Cool indigo forehead gloom gradient
        const gg = ctx.createLinearGradient(fcx, fcy - drawH * 0.12, fcx, fcy + drawH * 0.01);
        gg.addColorStop(0, "rgba(49, 68, 128, 0.44)");
        gg.addColorStop(1, "rgba(49, 68, 128, 0)");
        ctx.fillStyle = gg;
        ctx.beginPath();
        ctx.ellipse(fcx, fcy - drawH * 0.055, drawW * 0.095, drawH * 0.06, 0, 0, Math.PI * 2);
        ctx.fill();
        // 4 descending manga gloom lines
        ctx.strokeStyle = "rgba(112, 138, 210, 0.78)";
        ctx.lineWidth = Math.max(1.8, drawW * 0.0055);
        ctx.lineCap = "round";
        const xs = [ulx - drawW * 0.01, ulx + drawW * 0.022, urx + drawW * 0.015, urx + drawW * 0.044];
        xs.forEach((lx, i) => {
          const drift = ((t * 0.35 + i * 0.25) % 1) * drawH * 0.028;
          ctx.beginPath();
          ctx.moveTo(lx, ury - drawH * 0.04 + drift);
          ctx.lineTo(lx, ury + drawH * 0.045 + drift);
          ctx.stroke();
        });
      } else if (emo === "wave") {
        this._drawSparkle(ctx, urx + drawW * 0.025, ury, drawW * (0.024 + Math.sin(t * 5.2) * 0.006), "#ffd6a5", 0.9);
        this._drawSparkle(ctx, ulx - drawW * 0.005, uly + drawH * 0.02, drawW * (0.018 + Math.cos(t * 4.8) * 0.005), "#ff9ec4", 0.82);
      } else if (emo === "action") {
        this._drawSparkle(ctx, urx + drawW * 0.03, ury + drawH * 0.01, drawW * (0.028 + Math.sin(t * 8.0) * 0.007), "#fb7185", 0.94);
        this._drawSparkle(ctx, ulx, uly + drawH * 0.03, drawW * (0.018 + Math.cos(t * 7.5) * 0.005), "#fde047", 0.86);
      }

      ctx.restore();
    }

    _drawPlaceholder(ctx, cw, ch, t) {
      // Friendly minimal placeholder while sprites are missing/loading
      const cx = cw / 2;
      const cy = ch * 0.56 + Math.sin(t * 2) * 5;
      ctx.save();
      ctx.fillStyle = "rgba(255, 240, 236, 0.92)";
      ctx.strokeStyle = "rgba(255, 138, 128, 0.9)";
      ctx.lineWidth = 4 * this.dpr;
      ctx.beginPath();
      ctx.arc(cx, cy, cw * 0.24, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#5d4037";
      ctx.font = `600 ${Math.round(14 * this.dpr)}px sans-serif`;
      ctx.textAlign = "center";
      ctx.fillText("Akeno sedang memuat sprite...", cx, cy + cw * 0.34);
      ctx.restore();
    }
  }

  window.AkenoVTuberEngine = HanaVTuberEngine;
  window.HanaVTuberEngine = HanaVTuberEngine;
  window.AKENO_2D_POSES = POSES_2D;
})();
