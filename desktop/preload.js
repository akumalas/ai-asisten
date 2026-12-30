const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("hanaDesktop", {
  isElectron: true,
  apiBaseUrl: "http://127.0.0.1:8765",
  setIgnoreMouseEvents: (ignore, options) =>
    ipcRenderer.send("set-ignore-mouse-events", ignore, options),
  moveWindow: (dx, dy) => ipcRenderer.send("move-window", { dx, dy }),
  setAlwaysOnTop: (enabled) => ipcRenderer.send("set-always-on-top", enabled),
  resizeWindow: (width, height) => ipcRenderer.send("resize-window", { width, height }),
  minimizeWindow: () => ipcRenderer.send("minimize-window"),
  showWindow: () => ipcRenderer.send("show-window"),
  quitApp: () => ipcRenderer.send("quit-app"),
  onOpenSettings: (cb) => ipcRenderer.on("open-settings", () => cb()),
  onAlwaysOnTopChanged: (cb) => ipcRenderer.on("always-on-top-changed", (_e, val) => cb(val)),
  onToggleCleanMode: (cb) => ipcRenderer.on("toggle-clean-mode", () => cb()),
  onSetSpeechLanguage: (cb) => ipcRenderer.on("set-speech-language", (_e, lang) => cb(lang)),
  onSetPersonalityMode: (cb) => ipcRenderer.on("set-personality-mode", (_e, mode) => cb(mode)),
  onStopPiano: (cb) => ipcRenderer.on("stop-piano", () => cb()),
});
