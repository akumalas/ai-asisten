/**
 * Canvas 2D VTuber sprite engine for Akeno (Nano Banana transparent PNGs).
 * Features:
 * - Breathing cycle & gentle sway
 * - Natural randomized blinking
 * - Cross-fade + spring pop transitions between poses
 * - Web Audio API AnalyserNode real-time RMS lip-sync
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
      this.currentPoseId = "idle_closed";
      this.prevPoseId = null;
      this.transitionProgress = 1.0;
      this.popImpulse = 0;

      // Timing
      this.startTime = performance.now();
      this.lastFrameTime = this.startTime;
      this.nextBlinkAt = this.startTime + 2600 + Math.random() * 2400;
      this.blinkUntil = 0;
      this.poseRevertAt = 0;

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
      this.activeEmotion = safe;
      this.overridePose = null;
      const target = EMOTION_TO_POSE[safe];
      this._switchTo(this.images.has(target) ? target : "idle_closed");
      if (safe !== "neutral" && safe !== "listening" && holdMs > 0) {
        this.poseRevertAt = performance.now() + holdMs;
      } else {
        this.poseRevertAt = 0;
      }
    }

    setPoseOverride(poseId, holdMs = 0) {
      if (!this.images.has(poseId)) return;
      this.overridePose = poseId;
      this._switchTo(poseId);
      this.poseRevertAt = holdMs > 0 ? performance.now() + holdMs : 0;
    }

    clearPoseOverride() {
      this.overridePose = null;
      this.setEmotion("neutral", 0);
    }

    triggerBounce(emotion = "wave", holdMs = 2200) {
      this.popImpulse = 1.0;
      if (emotion) this.setEmotion(emotion, holdMs);
    }

    _switchTo(poseId) {
      if (poseId === this.currentPoseId) return;
      this.prevPoseId = this.currentPoseId;
      this.currentPoseId = poseId;
      this.transitionProgress = 0.0;
      this.popImpulse = Math.max(this.popImpulse, 0.7);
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
        const blob = new Blob([bytes], { type: "audio/mpeg" });
        const url = URL.createObjectURL(blob);
        this.currentBlobUrl = url;
        const audio = new Audio(url);
        audio.volume = 1.0;
        this.currentAudio = audio;
        this.isSpeaking = true;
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
    }

    _updateAudioVolume() {
      if (!this.isSpeaking || !this.analyser || !this.analyserData) {
        this.audioVolume *= 0.78;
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
        this.activeEmotion = "neutral";
      }

      // While speaking in neutral/idle emotion, drive real-time lip-sync sprites!
      const useLipSync = this.isSpeaking && this.activeEmotion === "neutral";
      if (useLipSync) {
        if (this.audioVolume > 0.34 && this.images.has("talk_open")) {
          return "talk_open";
        }
        if (this.audioVolume > 0.11 && this.images.has("talk_half")) {
          return "talk_half";
        }
        return "idle_closed";
      }

      // Expressive pose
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

    _render(now) {
      const dt = Math.min(0.05, (now - this.lastFrameTime) / 1000);
      this.lastFrameTime = now;
      const t = (now - this.startTime) / 1000;

      this._updateAudioVolume();

      const desired = this._pickFramePose(now);
      if (desired !== this.currentPoseId) {
        this._switchTo(desired);
      }

      // Smooth cross-fade (fast for lip-sync/blink, gentle for pose switches)
      const isFastSwap =
        (this.currentPoseId === "idle_blink" ||
          this.prevPoseId === "idle_blink" ||
          this.currentPoseId.startsWith("talk_") ||
          (this.prevPoseId && this.prevPoseId.startsWith("talk_")));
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

      // Breathing & subtle sway + speech bob
      const breathY = Math.sin(t * 2.15) * 3.8 * this.dpr;
      const breathScaleY = 1 + Math.sin(t * 2.15) * 0.011;
      const swayX = Math.sin(t * 0.95) * 2.5 * this.dpr;
      const swayRot = Math.sin(t * 0.95) * 0.012;
      const talkBobY = this.isSpeaking ? -Math.abs(Math.sin(t * 14.0)) * this.audioVolume * 7.5 * this.dpr : 0;
      const popScale = 1 + this.popImpulse * 0.035;

      // Compute centered bottom-aligned sprite bounds
      const baseSize = Math.min(cw * 0.94, ch * 0.96) * Math.min(1.08, this.scale);
      const drawW = baseSize * popScale;
      const drawH = baseSize * breathScaleY * popScale;
      const pivotX = cw / 2 + swayX;
      const pivotY = ch - 2 * this.dpr + breathY + talkBobY;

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
        ctx.rotate(swayRot);
        ctx.drawImage(img, -drawW / 2, -drawH, drawW, drawH);
        ctx.restore();
      };

      if (this.transitionProgress < 1.0 && this.prevPoseId && this.images.has(this.prevPoseId)) {
        drawLayer(this.images.get(this.prevPoseId), 1.0 - this.transitionProgress);
        drawLayer(curImg, this.transitionProgress);
      } else {
        drawLayer(curImg, 1.0);
      }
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
})();
