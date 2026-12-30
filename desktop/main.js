const { app, BrowserWindow, Tray, Menu, ipcMain, screen, nativeImage } = require("electron");
const { spawn } = require("child_process");
const http = require("http");
const path = require("path");
const fs = require("fs");

const API_HOST = "127.0.0.1";
const API_PORT = 8765;
const API_URL = `http://${API_HOST}:${API_PORT}`;

const ROOT_DIR = path.resolve(__dirname, "..");
const BACKEND_DIR = path.join(ROOT_DIR, "backend");
const PYTHON_EXE = path.join(BACKEND_DIR, ".venv", "Scripts", "python.exe");
const TRAY_ICON_PATH = path.join(ROOT_DIR, "assets", "sprites", "tray_icon.png");

let mainWindow = null;
let tray = null;
let backendProcess = null;
let weSpawnedBackend = false;
let isQuitting = false;
let alwaysOnTop = true;

function checkHealth() {
  return new Promise((resolve) => {
    const req = http.get(`${API_URL}/api/health`, { timeout: 1200 }, (res) => {
      res.resume();
      resolve(res.statusCode >= 200 && res.statusCode < 300);
    });
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function waitForBackend(timeoutMs = 15000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (await checkHealth()) return true;
    await new Promise((r) => setTimeout(r, 350));
  }
  return false;
}

async function ensureBackendRunning() {
  if (await checkHealth()) {
    console.log("[Akeno] Backend already running on", API_URL);
    return true;
  }

  const pyExe = fs.existsSync(PYTHON_EXE) ? PYTHON_EXE : "python";
  console.log("[Akeno] Starting backend:", pyExe);
  backendProcess = spawn(
    pyExe,
    ["-m", "uvicorn", "server:app", "--host", API_HOST, "--port", String(API_PORT)],
    {
      cwd: BACKEND_DIR,
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"],
    }
  );
  weSpawnedBackend = true;

  backendProcess.stdout.on("data", (d) => process.stdout.write(`[Backend] ${d}`));
  backendProcess.stderr.on("data", (d) => process.stderr.write(`[Backend] ${d}`));
  backendProcess.on("exit", (code) => {
    console.log("[Akeno] Backend exited with code", code);
    backendProcess = null;
  });

  return waitForBackend(15000);
}

function stopBackend() {
  if (backendProcess && weSpawnedBackend) {
    try {
      if (process.platform === "win32") {
        spawn("taskkill", ["/pid", String(backendProcess.pid), "/T", "/F"], { windowsHide: true });
      } else {
        backendProcess.kill("SIGTERM");
      }
    } catch (_) {}
    backendProcess = null;
  }
}

function createWindow() {
  const display = screen.getPrimaryDisplay();
  const { x: waX, y: waY, width: waW, height: waH } = display.workArea;
  const winW = 460;
  const winH = 660;

  mainWindow = new BrowserWindow({
    title: "",
    width: winW,
    height: winH,
    x: waX + waW - winW - 20,
    y: waY + waH - winH - 12,
    transparent: true,
    frame: false,
    thickFrame: false,
    alwaysOnTop: alwaysOnTop,
    hasShadow: false,
    roundedCorners: false,
    resizable: false,
    minimizable: false,
    maximizable: false,
    fullscreenable: false,
    autoHideMenuBar: true,
    useContentSize: true,
    skipTaskbar: false,
    backgroundColor: "#00000000",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      backgroundThrottling: false,
      spellcheck: false,
    },
  });

  mainWindow.setMenu(null);
  mainWindow.setMenuBarVisibility(false);
  mainWindow.webContents.setAudioMuted(false);
  mainWindow.webContents.on("console-message", (_event, level, message) => {
    if (level >= 2) console.log(`[Renderer:${level}] ${message}`);
  });
  mainWindow.on("page-title-updated", (e) => e.preventDefault());
  mainWindow.setAlwaysOnTop(alwaysOnTop, "floating");
  mainWindow.loadFile(path.join(__dirname, "renderer", "index.html"));

  mainWindow.on("hide", () => {
    try { mainWindow?.webContents?.setBackgroundThrottling(true); } catch (_) {}
  });
  mainWindow.on("show", () => {
    try { mainWindow?.webContents?.setBackgroundThrottling(false); } catch (_) {}
  });

  mainWindow.on("close", (e) => {
    if (!isQuitting) {
      e.preventDefault();
      mainWindow.hide();
    }
  });
}

function createTray() {
  let icon = nativeImage.createEmpty();
  if (fs.existsSync(TRAY_ICON_PATH)) {
    icon = nativeImage.createFromPath(TRAY_ICON_PATH);
  }
  tray = new Tray(icon);
  tray.setToolTip("Akeno — Asisten AI VTuber");

  const rebuildMenu = () => {
    const menu = Menu.buildFromTemplate([
      {
        label: mainWindow && mainWindow.isVisible() ? "Sembunyikan Akeno" : "Tampilkan Akeno",
        click: () => {
          if (!mainWindow) return;
          if (mainWindow.isVisible()) mainWindow.hide();
          else {
            mainWindow.show();
            mainWindow.focus();
          }
          rebuildMenu();
        },
      },
      {
        label: "Selalu di Atas (Always on Top)",
        type: "checkbox",
        checked: alwaysOnTop,
        click: (item) => {
          alwaysOnTop = item.checked;
          if (mainWindow) mainWindow.setAlwaysOnTop(alwaysOnTop, "floating");
          mainWindow?.webContents.send("always-on-top-changed", alwaysOnTop);
        },
      },
      {
        label: "Mode Clean (Sembunyikan UI)",
        click: () => {
          if (!mainWindow) return;
          mainWindow.show();
          mainWindow.focus();
          mainWindow.webContents.send("toggle-clean-mode");
        },
      },
      {
        label: "Kepribadian",
        submenu: [
          { label: "Onee-san Elegan", click: () => mainWindow?.webContents.send("set-personality-mode", "onee_san") },
          { label: "Manja Tsundere", click: () => mainWindow?.webContents.send("set-personality-mode", "tsundere") },
          { label: "Ceria Manis", click: () => mainWindow?.webContents.send("set-personality-mode", "cheerful") },
        ],
      },
      {
        label: "Bahasa Suara",
        submenu: [
          { label: "Otomatis (Ikuti Pengguna)", click: () => mainWindow?.webContents.send("set-speech-language", "auto") },
          { label: "Indonesia (Ekspresif HD)", click: () => mainWindow?.webContents.send("set-speech-language", "id") },
          { type: "separator" },
          { label: "Suara Jepang + Teks Indo", click: () => mainWindow?.webContents.send("set-speech-language", "ja_sub_id") },
          { label: "Suara Inggris + Teks Indo", click: () => mainWindow?.webContents.send("set-speech-language", "en_sub_id") },
          { type: "separator" },
          { label: "Jepang Penuh (日本語)", click: () => mainWindow?.webContents.send("set-speech-language", "ja") },
          { label: "Inggris Penuh (English)", click: () => mainWindow?.webContents.send("set-speech-language", "en") },
        ],
      },
      {
        label: "Stop Roblox Piano (F8)",
        click: () => mainWindow?.webContents.send("stop-piano"),
      },
      {
        label: "Buka Pengaturan",
        click: () => {
          if (!mainWindow) return;
          mainWindow.show();
          mainWindow.focus();
          mainWindow.webContents.send("open-settings");
        },
      },
      { type: "separator" },
      {
        label: "Keluar",
        click: () => {
          isQuitting = true;
          app.quit();
        },
      },
    ]);
    tray.setContextMenu(menu);
  };

  rebuildMenu();
  tray.on("click", () => {
    if (!mainWindow) return;
    if (mainWindow.isVisible()) mainWindow.focus();
    else mainWindow.show();
    rebuildMenu();
  });
}

// IPC Handlers
ipcMain.on("set-ignore-mouse-events", (_event, ignore, options) => {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  mainWindow.setIgnoreMouseEvents(Boolean(ignore), options || { forward: true });
});

ipcMain.on("move-window", (_event, { dx, dy }) => {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  const b = mainWindow.getBounds();
  mainWindow.setBounds({
    x: Math.round(b.x + dx),
    y: Math.round(b.y + dy),
    width: b.width,
    height: b.height,
  });
});

ipcMain.on("set-always-on-top", (_event, enabled) => {
  alwaysOnTop = Boolean(enabled);
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.setAlwaysOnTop(alwaysOnTop, "floating");
  }
});

ipcMain.on("resize-window", (_event, { width, height }) => {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  const [cx, cy] = mainWindow.getPosition();
  const [cw, ch] = mainWindow.getSize();
  const nw = Math.max(360, Math.min(720, Math.round(width)));
  const nh = Math.max(480, Math.min(820, Math.round(height)));
  // Keep bottom-right anchored while resizing
  mainWindow.setBounds({
    x: cx + (cw - nw),
    y: cy + (ch - nh),
    width: nw,
    height: nh,
  });
});

ipcMain.on("minimize-window", () => {
  if (mainWindow && !mainWindow.isDestroyed()) mainWindow.hide();
});

ipcMain.on("show-window", () => {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.show();
    mainWindow.focus();
  }
});

ipcMain.on("quit-app", () => {
  isQuitting = true;
  app.quit();
});

const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.commandLine.appendSwitch("autoplay-policy", "no-user-gesture-required");
  app.commandLine.appendSwitch("js-flags", "--max-old-space-size=192");
  app.commandLine.appendSwitch("disable-http-cache");
  app.commandLine.appendSwitch("disable-features", "Spellcheck,AutofillServerCommunication,MediaRouter");

  app.on("second-instance", () => {
    if (mainWindow) {
      if (!mainWindow.isVisible()) mainWindow.show();
      mainWindow.focus();
    }
  });

  app.whenReady().then(async () => {
    Menu.setApplicationMenu(null);
    await ensureBackendRunning();
    createWindow();
    createTray();
  });
}

app.on("before-quit", () => {
  isQuitting = true;
  stopBackend();
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});
