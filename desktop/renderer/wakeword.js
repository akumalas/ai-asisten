/**
 * Continuous hands-free Wake Word listener for Akeno ("Hey Akeno").
 * Uses lightweight Web Audio API RMS Voice Activity Detection (VAD) and uploads
 * only spoken utterances to POST /api/wake-check (auto-pauses while Akeno speaks).
 */
(function () {
  class AkenoWakeWordListener {
    constructor(apiBaseUrl, options = {}) {
      this.apiBaseUrl = apiBaseUrl || "";
      this.shouldPause = options.shouldPause || (() => false);
      this.onStatus = options.onStatus || (() => {});
      this.onTrigger = options.onTrigger || (() => {});

      this.running = false;
      this.stream = null;
      this.audioCtx = null;
      this.analyser = null;
      this.data = null;
      this.pollTimer = null;

      // VAD state
      this.isCapturing = false;
      this.recorder = null;
      this.chunks = [];
      this.loudSince = 0;
      this.lastLoudAt = 0;
      this.captureStartedAt = 0;
      this.isUploading = false;
      this.followupUntil = 0;

      // Tunable thresholds
      this.rmsThreshold = 0.024;
      this.minSpeechMs = 180;
      this.silenceStopMs = 950;
      this.maxUtteranceMs = 6500;
    }

    isRunning() {
      return this.running;
    }

    isInFollowup() {
      return Date.now() < this.followupUntil;
    }

    enterFollowupWindow(ms = 10000) {
      this.followupUntil = Date.now() + ms;
      if (this.running) this.onStatus("followup");
    }

    async start() {
      if (this.running) return true;
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        this.onStatus("error", "Mikrofon tidak tersedia.");
        return false;
      }

      try {
        this.stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
        const AC = window.AudioContext || window.webkitAudioContext;
        this.audioCtx = new AC();
        const src = this.audioCtx.createMediaStreamSource(this.stream);
        this.analyser = this.audioCtx.createAnalyser();
        this.analyser.fftSize = 512;
        this.data = new Uint8Array(this.analyser.frequencyBinCount);
        src.connect(this.analyser);

        this.running = true;
        this.loudSince = 0;
        this.onStatus("standby");
        this.pollTimer = setInterval(() => this._tick(), 80);
        return true;
      } catch (err) {
        this.onStatus("error", "Izin mikrofon ditolak.");
        return false;
      }
    }

    stop() {
      this.running = false;
      this.followupUntil = 0;
      if (this.pollTimer) {
        clearInterval(this.pollTimer);
        this.pollTimer = null;
      }
      if (this.isCapturing && this.recorder) {
        try {
          this.recorder.stop();
        } catch (_) {}
      }
      this.isCapturing = false;
      if (this.stream) {
        this.stream.getTracks().forEach((t) => t.stop());
        this.stream = null;
      }
      if (this.audioCtx) {
        this.audioCtx.close().catch(() => {});
        this.audioCtx = null;
      }
      this.onStatus("off");
    }

    _getRms() {
      if (!this.analyser || !this.data) return 0;
      this.analyser.getByteTimeDomainData(this.data);
      let sum = 0;
      for (let i = 0; i < this.data.length; i++) {
        const v = (this.data[i] - 128) / 128;
        sum += v * v;
      }
      return Math.sqrt(sum / this.data.length);
    }

    _tick() {
      if (!this.running) return;
      const now = Date.now();

      // Pause VAD while Akeno is speaking, manual mic is active, or request is in flight
      if (this.shouldPause() || this.isUploading) {
        this.loudSince = 0;
        if (this.isCapturing && this.recorder) {
          this._abortCapture();
        }
        return;
      }

      // Refresh indicator when follow-up window expires
      if (this.followupUntil && now > this.followupUntil && !this.isCapturing) {
        this.followupUntil = 0;
        this.onStatus("standby");
      }

      const rms = this._getRms();
      if (!this.isCapturing) {
        if (rms >= this.rmsThreshold) {
          if (!this.loudSince) this.loudSince = now;
          if (now - this.loudSince >= this.minSpeechMs) {
            this._startCapture(now);
          }
        } else {
          this.loudSince = 0;
        }
      } else {
        if (rms >= this.rmsThreshold * 0.75) {
          this.lastLoudAt = now;
        }
        const silentTooLong = now - this.lastLoudAt >= this.silenceStopMs;
        const tooLong = now - this.captureStartedAt >= this.maxUtteranceMs;
        if (silentTooLong || tooLong) {
          this._finishCapture();
        }
      }
    }

    _startCapture(now) {
      if (!this.stream || this.isCapturing) return;
      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : "audio/webm";
      try {
        this.recorder = new MediaRecorder(this.stream, { mimeType });
        this.chunks = [];
        this.aborted = false;
        this.recorder.ondataavailable = (e) => {
          if (e.data && e.data.size > 0) this.chunks.push(e.data);
        };
        this.recorder.onstop = () => {
          const wasAborted = this.aborted;
          this.isCapturing = false;
          this.loudSince = 0;
          if (wasAborted || !this.running) return;
          const blob = new Blob(this.chunks, { type: mimeType });
          if (blob.size >= 1800) {
            this._uploadUtterance(blob);
          }
        };
        this.isCapturing = true;
        this.captureStartedAt = now;
        this.lastLoudAt = now;
        this.recorder.start();
        this.onStatus("hearing");
      } catch (_) {
        this.isCapturing = false;
      }
    }

    _abortCapture() {
      this.aborted = true;
      try {
        this.recorder?.stop();
      } catch (_) {}
      this.isCapturing = false;
    }

    _finishCapture() {
      try {
        this.recorder?.stop();
      } catch (_) {
        this.isCapturing = false;
      }
    }

    async _uploadUtterance(blob) {
      this.isUploading = true;
      const followup = this.isInFollowup();
      try {
        const form = new FormData();
        form.append("audio", blob, "wake.webm");
        form.append("active_followup", followup ? "true" : "false");

        const resp = await fetch(`${this.apiBaseUrl}/api/wake-check`, {
          method: "POST",
          body: form,
        });
        const data = await resp.json();
        if (data && data.triggered) {
          this.onTrigger(data);
        } else if (this.running) {
          this.onStatus(this.isInFollowup() ? "followup" : "standby");
        }
      } catch (_) {
        if (this.running) this.onStatus("standby");
      } finally {
        this.isUploading = false;
      }
    }
  }

  window.AkenoWakeWordListener = AkenoWakeWordListener;
})();
