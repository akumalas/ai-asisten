/**
 * Real-time Three.js 3D VTuber Engine supporting BOTH:
 * - Half-body (waist-up) PBR GLB model (`dark_nun_gunslinger.glb`) with WebGL waist clipping plane,
 *   procedural 3D motion expressions, cursor tracking, speech bobbing, and dynamic rim lighting.
 * - Full rigged FBX model (`AkenoHimejima.fbx`) with 9 facial morph targets & humanoid bone poses.
 */
import * as THREE from "three";
import { FBXLoader } from "three/addons/loaders/FBXLoader.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const POSES_3D = [
  { id: "neutral", label: "Idle (Netral)", emotion: "neutral" },
  { id: "wave", label: "Menyapa", emotion: "wave" },
  { id: "happy", label: "Ceria", emotion: "happy" },
  { id: "thinking", label: "Berpikir", emotion: "thinking" },
  { id: "action", label: "Aksi / Tunjuk", emotion: "action" },
  { id: "surprised", label: "Terkejut", emotion: "surprised" },
  { id: "listening", label: "Mendengarkan", emotion: "listening" },
  { id: "wink", label: "Wink Menggoda", emotion: "wink" },
  { id: "sultry", label: "Elegan (Ara~)", emotion: "sultry" },
  { id: "shy", label: "Malu / Blush", emotion: "shy" },
  { id: "angry", label: "Marah / Kesal", emotion: "angry" },
  { id: "love", label: "Sayang / Manja", emotion: "love" },
  { id: "sad", label: "Sedih / Ngambek", emotion: "sad" },
];

// Pose definitions: morphs + bones (for rigged FBX) + bodyMotion & rimColor (for static GLB half-body)
const POSE_DEFS = {
  neutral: {
    morphs: { "vrc.v_ee": 0.14 },
    head: { pitch: 2, yaw: 0, roll: 1.5 },
    spine: { pitch: 0, roll: 0 },
    eyeGaze: { x: 0, y: 0 },
    armL: { raise: 14, fwd: 4, elbow: 14 },
    armR: { raise: 14, fwd: 4, elbow: 14 },
    body: { pitch: 0, yaw: 0, roll: 0, y: 0, z: 0 },
    rim: { color: 0xe6d4dc, intensity: 1.1 },
  },
  wave: {
    morphs: { "vrc.v_ee": 0.45, "vrc.v_aa": 0.16, blinkl: 0.18 },
    head: { pitch: -2, yaw: 5, roll: -8 },
    spine: { pitch: -2, roll: -3 },
    eyeGaze: { x: 0, y: 0 },
    armL: { raise: 14, fwd: 4, elbow: 16 },
    armR: { raise: 108, fwd: 20, elbow: 44, wave: true },
    body: { pitch: -2, yaw: -10, roll: -4.5, y: 0.012, z: 0.03, swayWave: true },
    rim: { color: 0xf5b971, intensity: 1.55 },
  },
  happy: {
    morphs: { blinkboth: 0.88, "vrc.v_ee": 0.72, "vrc.v_aa": 0.34 },
    head: { pitch: -3, yaw: 0, roll: 4 },
    spine: { pitch: -3, roll: 0 },
    eyeGaze: { x: 0, y: 0 },
    armL: { raise: 52, fwd: 28, elbow: 68 },
    armR: { raise: 52, fwd: 28, elbow: 68 },
    body: { pitch: -3, yaw: 0, roll: 3, y: 0.02, z: 0.04 },
    bounce: true,
    rim: { color: 0xffc88a, intensity: 1.7 },
  },
  thinking: {
    morphs: { "vrc.v_ff": 0.38, "vrc.v_oh": 0.18, blinkl: 0.08, blinkr: 0.08 },
    head: { pitch: -5, yaw: -8, roll: 9 },
    spine: { pitch: 2, roll: 2 },
    eyeGaze: { x: 6, y: -7 },
    armL: { raise: 14, fwd: 8, elbow: 22 },
    armR: { raise: 68, fwd: 52, elbow: 108 },
    body: { pitch: -4, yaw: 14, roll: 6.5, y: 0, z: -0.02 },
    rim: { color: 0x99b8ff, intensity: 1.45 },
  },
  action: {
    morphs: { "vrc.v_ee": 0.44, "vrc.v_aa": 0.22 },
    head: { pitch: -2, yaw: 6, roll: -4 },
    spine: { pitch: 3, roll: -2 },
    eyeGaze: { x: 0, y: 0 },
    armL: { raise: 18, fwd: 10, elbow: 26 },
    armR: { raise: 88, fwd: 62, elbow: 28, point: true },
    body: { pitch: 5, yaw: -14, roll: -2.5, y: 0.01, z: 0.08 },
    rim: { color: 0xd9384a, intensity: 2.0 },
  },
  surprised: {
    morphs: { blinkboth: 0, "vrc.v_oh": 0.88, "vrc.v_aa": 0.22 },
    head: { pitch: -7, yaw: 0, roll: 0 },
    spine: { pitch: -5, roll: 0 },
    eyeGaze: { x: 0, y: -2 },
    armL: { raise: 62, fwd: 44, elbow: 94 },
    armR: { raise: 62, fwd: 44, elbow: 94 },
    body: { pitch: -7, yaw: 0, roll: 0, y: 0.028, z: -0.07 },
    rim: { color: 0xffffff, intensity: 2.1 },
  },
  listening: {
    morphs: { "vrc.v_ee": 0.26, "vrc.v_ch": 0.1 },
    head: { pitch: 4, yaw: -5, roll: -9 },
    spine: { pitch: 5, roll: -2 },
    eyeGaze: { x: -2, y: 1 },
    armL: { raise: 14, fwd: 6, elbow: 16 },
    armR: { raise: 82, fwd: 34, elbow: 106 },
    body: { pitch: 5, yaw: 10, roll: -6, y: 0, z: 0.055 },
    rim: { color: 0xd9a86c, intensity: 1.4 },
  },
  wink: {
    morphs: { blinkr: 1.0, blinkl: 0.08, "vrc.v_ee": 0.56, "vrc.v_aa": 0.18 },
    head: { pitch: 2, yaw: 7, roll: -9 },
    spine: { pitch: 2, roll: -2 },
    eyeGaze: { x: -2, y: 1 },
    armL: { raise: 16, fwd: 8, elbow: 22 },
    armR: { raise: 70, fwd: 42, elbow: 92 },
    body: { pitch: 2, yaw: 12, roll: -7, y: 0.008, z: 0.045 },
    rim: { color: 0xe36682, intensity: 1.85 },
  },
  sultry: {
    morphs: { blinkboth: 0.36, "vrc.v_aa": 0.2, "vrc.v_ee": 0.28 },
    head: { pitch: 6, yaw: -6, roll: 8 },
    spine: { pitch: 3, roll: 2 },
    eyeGaze: { x: 2, y: -4 },
    armL: { raise: 22, fwd: 18, elbow: 40 },
    armR: { raise: 56, fwd: 40, elbow: 90 },
    body: { pitch: 4.5, yaw: -11, roll: 5.5, y: -0.006, z: 0.075 },
    rim: { color: 0xc9384a, intensity: 1.95 },
  },
  shy: {
    morphs: { blinkboth: 0.28, "vrc.v_ff": 0.24, "vrc.v_oh": 0.1 },
    head: { pitch: 9, yaw: 12, roll: -7 },
    spine: { pitch: 5, roll: 2 },
    eyeGaze: { x: -8, y: 6 },
    armL: { raise: 26, fwd: 30, elbow: 64 },
    armR: { raise: 26, fwd: 30, elbow: 64 },
    body: { pitch: 6, yaw: 16, roll: -4.5, y: -0.012, z: -0.03 },
    rim: { color: 0xf0a0b0, intensity: 1.55 },
  },
  angry: {
    morphs: { blinkl: 0.22, blinkr: 0.22, "vrc.v_ff": 0.55, "vrc.v_ch": 0.35 },
    head: { pitch: 4, yaw: -3, roll: -2 },
    spine: { pitch: 4, roll: 0 },
    eyeGaze: { x: 0, y: 1 },
    armL: { raise: 32, fwd: 20, elbow: 85 },
    armR: { raise: 32, fwd: 20, elbow: 85 },
    body: { pitch: 5, yaw: -6, roll: -1.5, y: 0.008, z: 0.06, shiver: true },
    rim: { color: 0xff3b30, intensity: 2.2 },
  },
  love: {
    morphs: { blinkboth: 0.45, "vrc.v_ee": 0.62, "vrc.v_aa": 0.18 },
    head: { pitch: -2, yaw: 4, roll: 7 },
    spine: { pitch: -2, roll: 2 },
    eyeGaze: { x: 0, y: -1 },
    armL: { raise: 42, fwd: 34, elbow: 78 },
    armR: { raise: 42, fwd: 34, elbow: 78 },
    body: { pitch: -2, yaw: 6, roll: 5, y: 0.018, z: 0.05 },
    bounce: true,
    rim: { color: 0xff6b9d, intensity: 1.85 },
  },
  sad: {
    morphs: { blinkboth: 0.55, "vrc.v_oh": 0.22, "vrc.v_ff": 0.18 },
    head: { pitch: 11, yaw: -5, roll: -6 },
    spine: { pitch: 6, roll: -1.5 },
    eyeGaze: { x: -4, y: 7 },
    armL: { raise: 8, fwd: 10, elbow: 18 },
    armR: { raise: 8, fwd: 10, elbow: 18 },
    body: { pitch: 7, yaw: -8, roll: -3.5, y: -0.022, z: -0.04 },
    rim: { color: 0x6b8cff, intensity: 1.25 },
  },
};

const ALL_MORPH_NAMES = [
  "blinkboth",
  "blinkl",
  "blinkr",
  "vrc.v_aa",
  "vrc.v_ee",
  "vrc.v_oh",
  "vrc.v_ch",
  "vrc.v_dd",
  "vrc.v_ff",
];

const DEG = Math.PI / 180;

class AkenoVTuber3DEngine {
  constructor(canvas, apiBaseUrl, options = {}) {
    this.canvas = canvas;
    this.apiBaseUrl = apiBaseUrl || "";
    this.modelType = options.modelType === "fbx" ? "fbx" : "glb";
    this.is3D = true;
    this.isStaticMesh = this.modelType === "glb";
    this.poses = POSES_3D;

    // Scene state
    this.ready = false;
    this.disposed = false;
    this.modelRoot = null;
    this.pivotGroup = null;
    this.bones = {};
    this.restQuats = {};
    this.morphMeshes = [];
    this.morphState = {};
    ALL_MORPH_NAMES.forEach((n) => (this.morphState[n] = 0));

    // Pose & animation state
    this.activeEmotion = "neutral";
    this.overridePose = null;
    this.currentPoseId = "neutral";
    this.poseRevertAt = 0;
    this.popImpulse = 0;
    this.scale = 1.0;
    this.userYaw = 0;
    this.pointerNorm = { x: 0, y: 0 };
    this.staticRot = { pitch: 0, yaw: 0, roll: 0, y: 0, z: 0 };
    this.rimColorCur = new THREE.Color(0xe6d4dc);
    this.rimColorTarget = new THREE.Color(0xe6d4dc);
    this.headY = 1.44;
    this.waistY = 0.80;

    // Timing
    this.startTime = performance.now();
    this.lastFrameTime = this.startTime;
    this.nextBlinkAt = this.startTime + 2500 + Math.random() * 2400;
    this.blinkUntil = 0;

    // Multi-gesture speaking choreographer
    this.speechGestureIdx = 0;
    this.speechGestureUntil = 0;
    this.vfxCanvas = null;
    this.vfxCtx = null;
    this.vfxTexture = null;
    this.vfxSprite = null;
    this.vfxAlpha = 0;
    this.vfxEmotion = "neutral";

    // Audio / Lip-sync
    this.isSpeaking = false;
    this.audioVolume = 0;
    this.lipSmooth = { aa: 0, oh: 0, ee: 0, ch: 0 };
    this.audioCtx = null;
    this.analyser = null;
    this.analyserData = null;
    this.freqData = null;
    this.currentSource = null;
    this.currentAudio = null;
    this.currentBlobUrl = null;

    const unlockAudio = () => {
      if (this.audioCtx && this.audioCtx.state === "suspended") {
        this.audioCtx.resume().catch(() => {});
      }
    };
    window.addEventListener("pointerdown", unlockAudio, { passive: true });
    window.addEventListener("keydown", unlockAudio, { passive: true });

    // Setup transparent WebGL renderer with local clipping enabled for clean waist-up cut
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(26, 1, 0.05, 50);

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      alpha: true,
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.localClippingEnabled = true;

    if (this.modelType === "glb") {
      this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 1.28;
      // Rich crisp studio lighting for dark-nun PBR sculpt
      const hemi = new THREE.HemisphereLight(0xfffaf6, 0x5c5368, 1.85);
      this.scene.add(hemi);
      const key = new THREE.DirectionalLight(0xfff6ee, 2.15);
      key.position.set(1.6, 2.6, 3.0);
      this.scene.add(key);
      const fill = new THREE.DirectionalLight(0xd8e4ff, 1.15);
      fill.position.set(-2.4, 1.6, 2.2);
      this.scene.add(fill);
      this.exprRimLight = new THREE.DirectionalLight(0xe6d4dc, 1.1);
      this.exprRimLight.position.set(-1.2, 2.1, -2.2);
      this.scene.add(this.exprRimLight);
      const rim2 = new THREE.DirectionalLight(0xffeedd, 0.9);
      rim2.position.set(1.8, 1.6, -2.0);
      this.scene.add(rim2);
    } else {
      this.renderer.toneMapping = THREE.NoToneMapping;
      const hemi = new THREE.HemisphereLight(0xfff9f6, 0x8d8299, 1.55);
      this.scene.add(hemi);
      const key = new THREE.DirectionalLight(0xffffff, 1.25);
      key.position.set(1.2, 2.4, 3.2);
      this.scene.add(key);
      const fill = new THREE.DirectionalLight(0xeef1ff, 0.55);
      fill.position.set(-2.0, 1.5, 2.0);
      this.scene.add(fill);
      this.exprRimLight = new THREE.DirectionalLight(0xffd6cc, 0.65);
      this.exprRimLight.position.set(-1.0, 2.2, -2.5);
      this.scene.add(this.exprRimLight);
    }

    // Pointer tracking + right-click horizontal orbit
    this._onPointerMove = (e) => {
      const r = this.canvas.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        this.pointerNorm.x = THREE.MathUtils.clamp(((e.clientX - r.left) / r.width) * 2 - 1, -1, 1);
        this.pointerNorm.y = THREE.MathUtils.clamp(((e.clientY - r.top) / r.height) * 2 - 1, -1, 1);
      }
    };
    window.addEventListener("mousemove", this._onPointerMove, { passive: true });

    let orbitActive = false;
    let orbitLastX = 0;
    this._onCtxMenu = (e) => e.preventDefault();
    this._onMouseDown = (e) => {
      if (e.button === 2 && this.isPointOverCharacter(e.clientX, e.clientY)) {
        orbitActive = true;
        orbitLastX = e.screenX;
      }
    };
    this._onMouseMoveOrbit = (e) => {
      if (!orbitActive) return;
      const limit = this.isStaticMesh ? 1.55 : 1.05;
      this.userYaw = THREE.MathUtils.clamp(this.userYaw + (e.screenX - orbitLastX) * 0.012, -limit, limit);
      orbitLastX = e.screenX;
    };
    this._onMouseUp = () => {
      orbitActive = false;
    };
    this._onDblRight = (e) => {
      if (e.button === 2) this.userYaw = 0;
    };
    this.canvas.addEventListener("contextmenu", this._onCtxMenu);
    this.canvas.addEventListener("mousedown", this._onMouseDown);
    this.canvas.addEventListener("dblclick", this._onDblRight);
    window.addEventListener("mousemove", this._onMouseMoveOrbit);
    window.addEventListener("mouseup", this._onMouseUp);

    this._onResize = () => this._resize();
    window.addEventListener("resize", this._onResize);
    this._resize();

    this._pixelBuf = new Uint8Array(4);
    this._rafId = null;
    this._loadPromise = null;
  }

  _resize() {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  async loadSprites() {
    if (this._loadPromise) return this._loadPromise;
    this._loadPromise = this.modelType === "glb" ? this._loadGlbModel() : this._loadFbxModel();
    return this._loadPromise;
  }

  async _loadGlbModel() {
    const gltfLoader = new GLTFLoader();
    gltfLoader.setCrossOrigin("anonymous");
    const gltf = await new Promise((resolve, reject) => {
      gltfLoader.load(`${this.apiBaseUrl}/model3d/dark_nun_gunslinger.glb`, resolve, undefined, reject);
    });
    if (this.disposed) return;

    const root = gltf.scene;
    const rawBox = new THREE.Box3().setFromObject(root);
    const rawSize = rawBox.getSize(new THREE.Vector3());
    const targetHeight = 1.65;
    const normScale = rawSize.y > 0.001 ? targetHeight / rawSize.y : 1;
    root.scale.setScalar(normScale);
    root.updateMatrixWorld(true);

    // This Tripo GLB faces +X by default -> rotate -90deg around Y so she faces straight toward +Z camera!
    root.rotation.y = -Math.PI / 2;
    root.updateMatrixWorld(true);

    // Rotate if X-depth vs Z-width indicates side orientation (inspect bounds)
    const box = new THREE.Box3().setFromObject(root);
    const size = box.getSize(new THREE.Vector3());
    console.log("[VTuber3D-GLB] Raw size:", rawSize.toArray().map((n) => Number(n.toFixed(3))), "Scaled:", size.toArray().map((n) => Number(n.toFixed(3))));
    const center = box.getCenter(new THREE.Vector3());
    root.position.set(-center.x, -box.min.y, -center.z);

    // Horizontal clipping plane keeping strictly waist-up (y >= 0.84 up to head top y = 1.65)
    this.waistY = 0.84;
    this.waistClipPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -this.waistY);

    root.traverse((obj) => {
      if (obj.isMesh) {
        obj.frustumCulled = false;
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => {
          if (!m) return;
          m.clippingPlanes = [this.waistClipPlane];
          m.clipShadows = false;
          m.side = THREE.DoubleSide;
          if (m.map) m.map.anisotropy = 4;
          // Lift overly glossy/dark Tripo roughness slightly for crisp silhouette readability
          if (typeof m.roughness === "number") m.roughness = Math.max(0.45, Math.min(0.88, m.roughness));
          if (typeof m.metalness === "number") m.metalness = Math.min(0.55, m.metalness);
          m.needsUpdate = true;
        });
      }
    });

    this.pivotGroup = new THREE.Group();
    // Place pivot center near waist so leans/tilts pivot naturally from her waist!
    root.position.y -= this.waistY;
    this.waistClipPlane.constant = -this.waistY;
    this.pivotGroup.position.set(0, this.waistY, 0);
    this.pivotGroup.add(root);
    this.scene.add(this.pivotGroup);
    this.modelRoot = root;
    this.headY = 1.48;
    this.isStaticMesh = true;
    this._mountVfxSprite(this.headY - this.waistY - 0.04);

    this._updateCameraFraming();
    this.ready = true;
    console.log("[VTuber3D-GLB] Loaded dark_nun_gunslinger.glb half-body cleanly!");
  }

  async _loadFbxModel() {
    const base = `${this.apiBaseUrl}/model3d`;
    const texLoader = new THREE.TextureLoader();
    texLoader.setCrossOrigin("anonymous");

    const loadTex = (filename) =>
      new Promise((resolve) => {
        texLoader.load(
          `${base}/${filename}`,
          (tex) => {
            tex.colorSpace = THREE.SRGBColorSpace;
            tex.anisotropy = 4;
            resolve(tex);
          },
          undefined,
          () => resolve(null)
        );
      });

    const [tDress1, tDress2, tHairs, tHead] = await Promise.all([
      loadTex("Dress1.png"),
      loadTex("Dress2.png"),
      loadTex("Hairs.png"),
      loadTex("Head.png"),
    ]);

    const texByMat = { dress1: tDress1, dress2: tDress2, hairs: tHairs, head: tHead };
    const fbxLoader = new FBXLoader();
    fbxLoader.setCrossOrigin("anonymous");

    const fbx = await new Promise((resolve, reject) => {
      fbxLoader.load(`${base}/AkenoHimejima.fbx`, resolve, undefined, reject);
    });
    if (this.disposed) return;

    const rawBox = new THREE.Box3().setFromObject(fbx);
    const rawSize = rawBox.getSize(new THREE.Vector3());
    const targetHeight = 1.65;
    const normScale = rawSize.y > 0.001 ? targetHeight / rawSize.y : 1;
    fbx.scale.setScalar(normScale);
    fbx.updateMatrixWorld(true);

    const box = new THREE.Box3().setFromObject(fbx);
    const center = box.getCenter(new THREE.Vector3());
    fbx.position.set(-center.x, -box.min.y, -center.z);

    const makeLitAnimeMat = (tex, origName) =>
      new THREE.MeshStandardMaterial({
        map: tex,
        color: 0xffffff,
        roughness: 0.94,
        metalness: 0.0,
        side: THREE.DoubleSide,
        emissive: tex ? 0xffffff : 0x000000,
        emissiveMap: tex,
        emissiveIntensity: 0.22,
        name: origName,
      });

    fbx.traverse((obj) => {
      if (obj.isBone) {
        this.bones[obj.name] = obj;
        this.restQuats[obj.name] = obj.quaternion.clone();
      }
      if (obj.isMesh) {
        obj.frustumCulled = false;
        if (obj.morphTargetDictionary && obj.morphTargetInfluences) {
          this.morphMeshes.push(obj);
        }
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        const nextMats = mats.map((m) => {
          const low = String(m?.name || "").toLowerCase();
          let tex = null;
          if (low.includes("dress1")) tex = texByMat.dress1;
          else if (low.includes("dress2")) tex = texByMat.dress2;
          else if (low.includes("hair")) tex = texByMat.hairs;
          else if (low.includes("head")) tex = texByMat.head;
          return makeLitAnimeMat(tex, m?.name || low);
        });
        obj.material = Array.isArray(obj.material) ? nextMats : nextMats[0];
      }
    });

    this.pivotGroup = new THREE.Group();
    this.pivotGroup.add(fbx);
    this.scene.add(this.pivotGroup);
    this.modelRoot = fbx;
    this.pivotGroup.updateMatrixWorld(true);

    if (this.bones.Head) {
      const headPos = new THREE.Vector3();
      this.bones.Head.getWorldPosition(headPos);
      this.headY = headPos.y;
    } else {
      this.headY = 1.42;
    }

    this._calibrateArmVectors();
    this.isStaticMesh = false;
    this._mountVfxSprite(this.headY - 0.02);
    this._updateCameraFraming();
    this.ready = true;
    console.log("[VTuber3D-FBX] Loaded Akeno FBX! Bones:", Object.keys(this.bones).length);
  }

  _calibrateArmVectors() {
    const captureDir = (upperName, childName) => {
      const u = this.bones[upperName];
      const c = this.bones[childName];
      if (!u || !c) return new THREE.Vector3(upperName.endsWith(".L") ? 1 : -1, -0.3, 0).normalize();
      const up = new THREE.Vector3();
      const cp = new THREE.Vector3();
      u.getWorldPosition(up);
      c.getWorldPosition(cp);
      const v = cp.sub(up);
      return v.lengthSq() > 1e-6 ? v.normalize() : new THREE.Vector3(upperName.endsWith(".L") ? 1 : -1, 0, 0);
    };
    this.armRestDirL = captureDir("UpperArm.L", "Forearm.L");
    this.armRestDirR = captureDir("UpperArm.R", "Forearm.R");
    this.foreRestDirL = captureDir("Forearm.L", "Hand.L");
    this.foreRestDirR = captureDir("Forearm.R", "Hand.R");
  }

  _mountVfxSprite(localY) {
    if (!this.pivotGroup) return;
    if (this.vfxSprite) {
      this.pivotGroup.remove(this.vfxSprite);
      this.vfxTexture?.dispose();
      this.vfxSprite.material?.dispose();
    }
    this.vfxCanvas = document.createElement("canvas");
    this.vfxCanvas.width = 256;
    this.vfxCanvas.height = 256;
    this.vfxCtx = this.vfxCanvas.getContext("2d");
    this.vfxTexture = new THREE.CanvasTexture(this.vfxCanvas);
    this.vfxTexture.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.SpriteMaterial({
      map: this.vfxTexture,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      opacity: 0,
    });
    this.vfxSprite = new THREE.Sprite(mat);
    this.vfxSprite.scale.set(0.68, 0.68, 1);
    this.vfxSprite.position.set(0, localY, 0.22);
    this.vfxSprite.renderOrder = 10;
    this.pivotGroup.add(this.vfxSprite);
  }

  _updateSpeakingGesture(now) {
    if (!this.isSpeaking) return "none";
    const modes = ["nod_affirm", "tilt_left", "tilt_right", "lean_close", "bounce_lively"];
    if (now >= this.speechGestureUntil) {
      let next = Math.floor(Math.random() * modes.length);
      if (next === this.speechGestureIdx) next = (next + 1) % modes.length;
      this.speechGestureIdx = next;
      this.speechGestureUntil = now + 1700 + Math.random() * 800;
    }
    return modes[this.speechGestureIdx];
  }

  _drawVfxHeart(ctx, x, y, size, color, alpha = 1) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(x, y);
    ctx.fillStyle = color;
    const s = size * 0.5;
    ctx.beginPath();
    ctx.moveTo(0, s * 0.9);
    ctx.bezierCurveTo(-s * 1.5, s * 0.1, -s * 1.35, -s * 1.05, 0, -s * 0.35);
    ctx.bezierCurveTo(s * 1.35, -s * 1.05, s * 1.5, s * 0.1, 0, s * 0.9);
    ctx.fill();
    ctx.restore();
  }

  _drawVfxSparkle(ctx, x, y, size, color, alpha = 1) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(x, y);
    ctx.fillStyle = color;
    ctx.beginPath();
    const inner = size * 0.22;
    for (let i = 0; i < 8; i++) {
      const a = (i * Math.PI) / 4;
      const r = i % 2 === 0 ? size : inner;
      if (i === 0) ctx.moveTo(Math.cos(a) * r, Math.sin(a) * r);
      else ctx.lineTo(Math.cos(a) * r, Math.sin(a) * r);
    }
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  _updateVfxBillboard(t, dt, activeKey) {
    if (!this.vfxSprite || !this.vfxCtx || !this.vfxTexture) return;
    if (activeKey && activeKey !== "neutral") {
      this.vfxEmotion = activeKey;
      this.vfxAlpha = Math.min(1, this.vfxAlpha + dt * 4.5);
    } else {
      this.vfxAlpha = Math.max(0, this.vfxAlpha - dt * 3.5);
    }
    this.vfxSprite.material.opacity = this.vfxAlpha;
    if (this.vfxAlpha <= 0.01) return;

    const ctx = this.vfxCtx;
    ctx.clearRect(0, 0, 256, 256);
    const emo = this.vfxEmotion;

    if (emo === "shy") {
      const pulse = 0.8 + Math.sin(t * 4.5) * 0.2;
      const drawBlush = (cx, cy) => {
        const g = ctx.createRadialGradient(cx, cy, 2, cx, cy, 28);
        g.addColorStop(0, `rgba(255, 86, 128, ${0.65 * pulse})`);
        g.addColorStop(1, "rgba(255, 130, 165, 0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.ellipse(cx, cy, 28, 16, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = `rgba(245, 72, 112, ${0.78 * pulse})`;
        ctx.lineWidth = 2.6;
        ctx.lineCap = "round";
        for (let i = -1; i <= 1; i++) {
          ctx.beginPath();
          ctx.moveTo(cx + i * 9 - 3, cy + 5);
          ctx.lineTo(cx + i * 9 + 3, cy - 5);
          ctx.stroke();
        }
      };
      drawBlush(92, 146);
      drawBlush(164, 146);
    } else if (emo === "angry") {
      const pulse = 1 + Math.sin(t * 11) * 0.14;
      ctx.save();
      ctx.translate(194, 62);
      ctx.scale(pulse, pulse);
      for (const [col, lw] of [["rgba(255,255,255,0.92)", 8], ["#ff2d42", 4]]) {
        ctx.strokeStyle = col;
        ctx.lineWidth = lw;
        ctx.lineCap = "round";
        for (let i = 0; i < 4; i++) {
          ctx.save();
          ctx.rotate((i * Math.PI) / 2);
          ctx.beginPath();
          ctx.moveTo(6, -15);
          ctx.quadraticCurveTo(5, -5, 15, -6);
          ctx.stroke();
          ctx.restore();
        }
      }
      ctx.restore();
      for (let i = 0; i < 2; i++) {
        const p = (t * 1.1 + i * 0.5) % 1;
        ctx.save();
        ctx.globalAlpha = (1 - p) * 0.85;
        ctx.fillStyle = "#fff1f2";
        ctx.beginPath();
        ctx.arc(i === 0 ? 58 : 212, 74 - p * 36, 9 + p * 8, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    } else if (emo === "love") {
      const cols = ["#ff5c8a", "#ff8fab", "#f43f5e", "#ffb3c6"];
      for (let i = 0; i < 4; i++) {
        const p = (t * 0.52 + i * 0.25) % 1;
        const side = i % 2 === 0 ? -1 : 1;
        const hx = 128 + side * (62 + (i % 2) * 18) + Math.sin(p * 6 + i) * 10;
        const hy = 148 - p * 110;
        const a = p < 0.2 ? p / 0.2 : p > 0.75 ? (1 - p) / 0.25 : 1;
        this._drawVfxHeart(ctx, hx, hy, 22 + (i % 2) * 8, cols[i], a);
      }
    } else if (emo === "happy" || emo === "wave" || emo === "wink") {
      this._drawVfxSparkle(ctx, 56, 76, 16 + Math.sin(t * 6) * 4, "#ffe066", 0.95);
      this._drawVfxSparkle(ctx, 200, 68, 18 + Math.cos(t * 5.5) * 4, "#ff99c8", 0.95);
      if (emo === "wink") this._drawVfxHeart(ctx, 198, 96, 22, "#ff6b9d", 0.95);
    } else if (emo === "sultry") {
      const p = (t * 0.36) % 1;
      this._drawVfxHeart(ctx, 196, 98 - p * 54, 20, "#e11d48", 1 - p);
      this._drawVfxSparkle(ctx, 60, 88, 14 + Math.sin(t * 3.8) * 3, "#f6c8a8", 0.9);
    } else if (emo === "surprised") {
      ctx.save();
      ctx.translate(198, 62);
      ctx.strokeStyle = "#ffe066";
      ctx.lineWidth = 4.5;
      ctx.lineCap = "round";
      [-0.95, -0.45, 0.05, 0.52].forEach((a, i) => {
        ctx.beginPath();
        ctx.moveTo(Math.cos(a) * 10, Math.sin(a) * 10);
        ctx.lineTo(Math.cos(a) * (i % 2 === 0 ? 34 : 26), Math.sin(a) * (i % 2 === 0 ? 34 : 26));
        ctx.stroke();
      });
      ctx.restore();
    } else if (emo === "thinking") {
      const qy = Math.sin(t * 3.0) * 6;
      ctx.save();
      ctx.translate(194, 62 + qy);
      ctx.strokeStyle = "#93c5fd";
      ctx.lineWidth = 5;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.arc(0, -10, 12, Math.PI * 1.05, Math.PI * 0.18, false);
      ctx.quadraticCurveTo(4, 4, 0, 10);
      ctx.stroke();
      ctx.fillStyle = "#93c5fd";
      ctx.beginPath();
      ctx.arc(0, 20, 3.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    } else if (emo === "sad") {
      ctx.strokeStyle = "rgba(112, 138, 210, 0.85)";
      ctx.lineWidth = 4;
      ctx.lineCap = "round";
      [54, 70, 186, 202].forEach((lx, i) => {
        const d = ((t * 0.4 + i * 0.25) % 1) * 18;
        ctx.beginPath();
        ctx.moveTo(lx, 42 + d);
        ctx.lineTo(lx, 90 + d);
        ctx.stroke();
      });
    } else if (emo === "action") {
      this._drawVfxSparkle(ctx, 200, 74, 18 + Math.sin(t * 8) * 4, "#fb7185", 0.95);
    }

    this.vfxTexture.needsUpdate = true;
  }

  _updateCameraFraming() {
    const sc = Math.max(0.75, Math.min(1.25, this.scale));
    if (this.modelType === "glb") {
      // Frame cleanly waist-up (y=0.84..1.65) with headroom at top for dialogue card and margin above composer
      const dist = 2.58 / sc;
      this.camera.position.set(0, 1.38, dist);
      this.camera.lookAt(0, 1.30, 0);
    } else {
      const hy = this.headY || 1.42;
      const dist = 1.98 / sc;
      this.camera.position.set(0, hy - 0.14, dist);
      this.camera.lookAt(0, hy - 0.24, 0);
    }
  }

  setScale(scale) {
    this.scale = Math.max(0.75, Math.min(1.25, Number(scale) || 1.0));
    this._updateCameraFraming();
  }

  setEmotion(emotion, holdMs = 4500) {
    const safe = POSE_DEFS[emotion] ? emotion : "neutral";
    this.activeEmotion = safe;
    this.overridePose = null;
    this.currentPoseId = safe;
    if (safe !== "neutral" && safe !== "listening" && holdMs > 0) {
      this.poseRevertAt = performance.now() + holdMs;
    } else {
      this.poseRevertAt = 0;
    }
  }

  setPoseOverride(poseId, holdMs = 0) {
    if (!POSE_DEFS[poseId]) return;
    this.overridePose = poseId;
    this.currentPoseId = poseId;
    this.poseRevertAt = holdMs > 0 ? performance.now() + holdMs : 0;
  }

  clearPoseOverride() {
    this.overridePose = null;
    this.setEmotion("neutral", 0);
  }

  triggerBounce(emotion = "happy", holdMs = 2400) {
    this.popImpulse = 1.0;
    if (emotion) this.setEmotion(emotion, holdMs);
  }

  _applyBoneWorldDir(boneName, restDirWorld, targetDirWorld, blendAlpha) {
    const bone = this.bones[boneName];
    const restQ = this.restQuats[boneName];
    if (!bone || !restQ || !bone.parent) return;

    const parentWorldQ = new THREE.Quaternion();
    bone.parent.getWorldQuaternion(parentWorldQ);

    const deltaWorld = new THREE.Quaternion().setFromUnitVectors(
      restDirWorld.clone().normalize(),
      targetDirWorld.clone().normalize()
    );
    const restWorldQ = parentWorldQ.clone().multiply(restQ);
    const desiredWorldQ = deltaWorld.multiply(restWorldQ);
    const desiredLocalQ = parentWorldQ.clone().invert().multiply(desiredWorldQ);
    bone.quaternion.slerp(desiredLocalQ, blendAlpha);
  }

  _applyBoneWorldEuler(boneName, pitchDeg, yawDeg, rollDeg, blendAlpha) {
    const bone = this.bones[boneName];
    const restQ = this.restQuats[boneName];
    if (!bone || !restQ || !bone.parent) return;

    const parentWorldQ = new THREE.Quaternion();
    bone.parent.getWorldQuaternion(parentWorldQ);
    const deltaWorld = new THREE.Quaternion().setFromEuler(
      new THREE.Euler(pitchDeg * DEG, yawDeg * DEG, rollDeg * DEG, "YXZ")
    );
    const restWorldQ = parentWorldQ.clone().multiply(restQ);
    const desiredWorldQ = deltaWorld.multiply(restWorldQ);
    const desiredLocalQ = parentWorldQ.clone().invert().multiply(desiredWorldQ);
    bone.quaternion.slerp(desiredLocalQ, blendAlpha);
  }

  _poseArm(side, cfg, t, blendAlpha) {
    const isL = side === "L";
    const signX = isL ? 1 : -1;
    const upperName = isL ? "UpperArm.L" : "UpperArm.R";
    const foreName = isL ? "Forearm.L" : "Forearm.R";
    const restUpper = isL ? this.armRestDirL : this.armRestDirR;
    const restFore = isL ? this.foreRestDirL : this.foreRestDirR;

    const raise = (cfg?.raise ?? 14) * DEG;
    const fwd = (cfg?.fwd ?? 5) * DEG;
    const elbow = (cfg?.elbow ?? 14) * DEG;

    const upperTarget = new THREE.Vector3(
      signX * Math.sin(raise),
      -Math.cos(raise),
      Math.sin(fwd) * 0.72
    ).normalize();
    this._applyBoneWorldDir(upperName, restUpper, upperTarget, blendAlpha);
    if (this.bones[upperName]) this.bones[upperName].updateMatrixWorld(true);

    let foreX = signX * Math.max(0.05, Math.sin(raise) - Math.sin(elbow) * 0.55);
    let foreY = -Math.cos(raise) + Math.sin(elbow) * 0.92;
    let foreZ = Math.sin(fwd) * 0.5 + Math.sin(elbow) * 0.45;
    if (cfg?.wave) {
      foreX += Math.sin(t * 7.5) * 0.32;
      foreY = 0.85;
      foreZ = 0.28;
    } else if (cfg?.point) {
      foreX = signX * 0.25;
      foreY = 0.32;
      foreZ = 0.9;
    }
    const foreTarget = new THREE.Vector3(foreX, foreY, foreZ).normalize();
    this._applyBoneWorldDir(foreName, restFore, foreTarget, blendAlpha);

    if (this.bones[`Index1.${side}`]) {
      const curl = cfg?.point ? 0 : 12;
      const otherCurl = cfg?.point ? 72 : 18;
      this._applyBoneWorldEuler(`Index1.${side}`, curl, 0, 0, blendAlpha);
      this._applyBoneWorldEuler(`Middle1.${side}`, otherCurl, 0, 0, blendAlpha);
      this._applyBoneWorldEuler(`Ring1.${side}`, otherCurl, 0, 0, blendAlpha);
      this._applyBoneWorldEuler(`Pinky1.${side}`, otherCurl, 0, 0, blendAlpha);
    }
  }

  async playSpeechBase64(base64Mp3, onEnd) {
    this.stopSpeech();
    if (!base64Mp3) {
      if (onEnd) onEnd();
      return;
    }

    let bytes;
    try {
      const binary = atob(base64Mp3);
      bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    } catch (err) {
      console.warn("[VTuber3D] Base64 decode failed:", err);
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
          this.freqData = new Uint8Array(this.analyser.frequencyBinCount);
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
      console.warn("[VTuber3D] WebAudio decode failed, fallback Blob:", err);
    }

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
      console.warn("[VTuber3D] Blob audio fallback failed:", err);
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

  _updateAudioVisemes(dt) {
    if (!this.isSpeaking || !this.analyser || !this.analyserData || !this.freqData) {
      this.audioVolume *= Math.pow(0.05, dt);
      this.lipSmooth.aa *= Math.pow(0.004, dt);
      this.lipSmooth.oh *= Math.pow(0.004, dt);
      this.lipSmooth.ee *= Math.pow(0.004, dt);
      this.lipSmooth.ch *= Math.pow(0.004, dt);
      return;
    }

    this.analyser.getByteTimeDomainData(this.analyserData);
    this.analyser.getByteFrequencyData(this.freqData);

    let sum = 0;
    for (let i = 0; i < this.analyserData.length; i++) {
      const v = (this.analyserData[i] - 128) / 128;
      sum += v * v;
    }
    const rms = Math.sqrt(sum / this.analyserData.length);
    this.audioVolume = this.audioVolume * 0.4 + Math.min(1, rms * 5.2) * 0.6;

    let low = 0, mid = 0, high = 0;
    const n = this.freqData.length;
    for (let i = 2; i < Math.min(n, 10); i++) low += this.freqData[i];
    for (let i = 10; i < Math.min(n, 28); i++) mid += this.freqData[i];
    for (let i = 28; i < Math.min(n, 58); i++) high += this.freqData[i];
    const total = low + mid + high + 1;
    const vol = this.audioVolume;

    const k = Math.min(1, dt * 18);
    this.lipSmooth.aa += (THREE.MathUtils.clamp(vol * (mid / total) * 2.1, 0, 0.95) - this.lipSmooth.aa) * k;
    this.lipSmooth.oh += (THREE.MathUtils.clamp(vol * (low / total) * 1.9, 0, 0.72) - this.lipSmooth.oh) * k;
    this.lipSmooth.ee += (THREE.MathUtils.clamp(vol * (high / total) * 1.7, 0, 0.55) - this.lipSmooth.ee) * k;
    this.lipSmooth.ch += ((vol > 0.08 && vol < 0.25 ? 0.28 : 0) - this.lipSmooth.ch) * k;
  }

  isPointOverCharacter(clientX, clientY) {
    if (!this.ready) return false;
    const rect = this.canvas.getBoundingClientRect();
    if (clientX < rect.left || clientX > rect.right || clientY < rect.top || clientY > rect.bottom) {
      return false;
    }
    const gl = this.renderer.getContext();
    const dpr = this.renderer.getPixelRatio();
    const x = Math.floor((clientX - rect.left) * dpr);
    const y = Math.floor((rect.height - (clientY - rect.top)) * dpr);
    gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, this._pixelBuf);
    return this._pixelBuf[3] > 20;
  }

  start() {
    if (this._rafId) return;
    const loop = (now) => {
      if (this.disposed) return;
      this._render(now);
      this._rafId = requestAnimationFrame(loop);
    };
    this._rafId = requestAnimationFrame(loop);
  }

  _render(now) {
    const dt = Math.min(0.05, (now - this.lastFrameTime) / 1000);
    this.lastFrameTime = now;
    const t = (now - this.startTime) / 1000;

    this._updateAudioVisemes(dt);

    if (this.ready && this.pivotGroup) {
      if (this.poseRevertAt && now > this.poseRevertAt && !this.isSpeaking) {
        this.poseRevertAt = 0;
        if (!this.overridePose) {
          this.activeEmotion = "neutral";
          this.currentPoseId = "neutral";
        }
      }

      const activeKey = this.overridePose || this.activeEmotion;
      const pose = POSE_DEFS[activeKey] || POSE_DEFS.neutral;
      const blend = Math.min(1, dt * 6.5);
      this.popImpulse *= Math.pow(0.002, dt);
      const spGesture = this._updateSpeakingGesture(now);
      this._updateVfxBillboard(t, dt, activeKey);

      if (this.isStaticMesh) {
        // ---- Procedural Half-Body GLB Animation + Multi-Gesture Speech + Dynamic Rim Lighting ----
        const b = pose.body || { pitch: 0, yaw: 0, roll: 0, y: 0, z: 0 };
        const breathY = Math.sin(t * 2.0) * 0.008;
        const breathScale = 1 + Math.sin(t * 2.0) * 0.006;
        const bounceY = pose.bounce ? Math.abs(Math.sin(t * 5.2)) * 0.022 : 0;
        const waveRoll = b.swayWave ? Math.sin(t * 5.8) * 3.4 : 0;
        const shiverX = b.shiver ? Math.sin(t * 28) * 1.4 : 0;

        let gPitch = 0, gYaw = 0, gRoll = 0, gY = 0, gZ = 0;
        if (this.isSpeaking) {
          const v = this.audioVolume;
          if (spGesture === "nod_affirm") {
            gPitch = Math.sin(t * 9.5) * (2.5 + v * 5.5);
            gY = Math.abs(Math.sin(t * 9.5)) * v * 0.014;
          } else if (spGesture === "tilt_left") {
            gRoll = -5.5 - v * 2.2;
            gYaw = -6.0;
          } else if (spGesture === "tilt_right") {
            gRoll = 5.5 + v * 2.2;
            gYaw = 6.0;
          } else if (spGesture === "lean_close") {
            gZ = 0.045 + v * 0.015;
            gPitch = 3.0;
          } else if (spGesture === "bounce_lively") {
            gY = Math.abs(Math.sin(t * 13.0)) * (0.01 + v * 0.022);
            gRoll = Math.sin(t * 6.5) * (2.2 + v * 3.4);
          }
        }

        const targetPitch = (b.pitch + gPitch + this.pointerNorm.y * 4.5) * DEG;
        const targetYaw = this.userYaw + (b.yaw + gYaw + this.pointerNorm.x * 9.0 + Math.sin(t * 0.72) * 3.2) * DEG;
        const targetRoll = (b.roll + waveRoll + shiverX + gRoll + Math.sin(t * 0.9) * 1.4) * DEG;
        const targetY = this.waistY + b.y + breathY + gY + bounceY + this.popImpulse * 0.03;
        const targetZ = b.z + gZ;

        const s = Math.min(1, dt * 6.0);
        this.staticRot.pitch += (targetPitch - this.staticRot.pitch) * s;
        this.staticRot.yaw += (targetYaw - this.staticRot.yaw) * s;
        this.staticRot.roll += (targetRoll - this.staticRot.roll) * s;
        this.staticRot.y += (targetY - this.staticRot.y) * s;
        this.staticRot.z += (targetZ - this.staticRot.z) * s;

        this.pivotGroup.position.set(0, this.staticRot.y, this.staticRot.z);
        this.pivotGroup.rotation.order = "YXZ";
        this.pivotGroup.rotation.set(this.staticRot.pitch, this.staticRot.yaw, this.staticRot.roll);
        this.pivotGroup.scale.set(1, breathScale + this.popImpulse * 0.025, 1);

        // Keep clipping plane locked to world waistY so bottom cut stays razor straight during tilts!
        if (this.waistClipPlane) {
          this.waistClipPlane.constant = -this.waistY;
        }

        // Smooth emotion-reactive rim light
        if (this.exprRimLight && pose.rim) {
          this.rimColorTarget.setHex(pose.rim.color);
          this.rimColorCur.lerp(this.rimColorTarget, Math.min(1, dt * 5.0));
          this.exprRimLight.color.copy(this.rimColorCur);
          const speakBoost = this.isSpeaking ? this.audioVolume * 0.75 : 0;
          this.exprRimLight.intensity += (pose.rim.intensity + speakBoost - this.exprRimLight.intensity) * Math.min(1, dt * 6.0);
        }
      } else {
        // ---- Rigged FBX Animation + 9 Morph Targets ----
        const breath = Math.sin(t * 2.0) * 0.008;
        const swayYaw = Math.sin(t * 0.72) * 0.035;
        const talkBob = this.isSpeaking ? Math.sin(t * 14.0) * this.audioVolume * 0.008 : 0;
        const bounceY = pose.bounce ? Math.abs(Math.sin(t * 5.2)) * 0.018 : 0;

        this.pivotGroup.position.y = breath + talkBob + bounceY + this.popImpulse * 0.025;
        this.pivotGroup.rotation.y += (this.userYaw + swayYaw - this.pivotGroup.rotation.y) * Math.min(1, dt * 8);

        this._applyBoneWorldEuler("Spine1", (pose.spine?.pitch || 0) + Math.sin(t * 2.0) * 1.4, 0, (pose.spine?.roll || 0) + Math.sin(t * 0.9) * 1.2, blend);
        let hPitch = 0, hYaw = 0, hRoll = 0;
        let effArmL = pose.armL;
        let effArmR = pose.armR;
        if (this.isSpeaking) {
          const v = this.audioVolume;
          if (spGesture === "nod_affirm") {
            hPitch = Math.sin(t * 9.5) * (2.5 + v * 5.0);
            effArmR = { raise: 36 + v * 16, fwd: 28, elbow: 62 };
          } else if (spGesture === "tilt_left") {
            hRoll = -7.0;
            hYaw = -5.0;
          } else if (spGesture === "tilt_right") {
            hRoll = 7.0;
            hYaw = 5.0;
          } else if (spGesture === "lean_close") {
            hPitch = 4.0;
            effArmL = { raise: 30 + v * 12, fwd: 26, elbow: 58 };
            effArmR = { raise: 30 + v * 12, fwd: 26, elbow: 58 };
          } else if (spGesture === "bounce_lively") {
            hRoll = Math.sin(t * 7.2) * (3.0 + v * 3.5);
            effArmR = { raise: 52 + Math.sin(t * 6.0) * 10, fwd: 34, elbow: 84 };
          }
        }
        this._applyBoneWorldEuler("Head", (pose.head?.pitch || 0) + hPitch + this.pointerNorm.y * 4.5, (pose.head?.yaw || 0) + hYaw + this.pointerNorm.x * 7.5, (pose.head?.roll || 0) + hRoll + Math.sin(t * 0.85) * 1.8, blend);
        this._applyBoneWorldEuler("Eye.L", (pose.eyeGaze?.y || 0) + this.pointerNorm.y * 4.0, (pose.eyeGaze?.x || 0) + this.pointerNorm.x * 6.0, 0, Math.min(1, dt * 10));
        this._applyBoneWorldEuler("Eye.R", (pose.eyeGaze?.y || 0) + this.pointerNorm.y * 4.0, (pose.eyeGaze?.x || 0) + this.pointerNorm.x * 6.0, 0, Math.min(1, dt * 10));
        this._poseArm("L", effArmL, t, blend);
        this._poseArm("R", effArmR, t, blend);

        let autoBlink = 0;
        const eyesForced = (pose.morphs?.blinkboth || 0) > 0.25 || (pose.morphs?.blinkl || 0) > 0.5 || (pose.morphs?.blinkr || 0) > 0.5;
        if (!eyesForced) {
          if (now >= this.nextBlinkAt) {
            this.blinkUntil = now + 135;
            this.nextBlinkAt = now + 2600 + Math.random() * 2800;
          }
          if (now < this.blinkUntil) autoBlink = 1.0;
        }

        const mSpeed = Math.min(1, dt * 14);
        for (const name of ALL_MORPH_NAMES) {
          let target = pose.morphs?.[name] || 0;
          if (name === "blinkboth" && autoBlink > 0) target = Math.max(target, autoBlink);
          if (this.isSpeaking) {
            if (name === "vrc.v_aa") target = Math.max(target * 0.35, this.lipSmooth.aa);
            else if (name === "vrc.v_oh") target = Math.max(target * 0.3, this.lipSmooth.oh);
            else if (name === "vrc.v_ee") target = Math.max(target * 0.45, this.lipSmooth.ee);
            else if (name === "vrc.v_ch") target = Math.max(target * 0.3, this.lipSmooth.ch);
          }
          this.morphState[name] += (target - this.morphState[name]) * mSpeed;
        }

        for (const mesh of this.morphMeshes) {
          const dict = mesh.morphTargetDictionary;
          const inf = mesh.morphTargetInfluences;
          for (const name of ALL_MORPH_NAMES) {
            if (name in dict) inf[dict[name]] = this.morphState[name];
          }
        }
      }
    }

    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    this.disposed = true;
    this.stopSpeech();
    if (this._rafId) cancelAnimationFrame(this._rafId);
    window.removeEventListener("mousemove", this._onPointerMove);
    window.removeEventListener("mousemove", this._onMouseMoveOrbit);
    window.removeEventListener("mouseup", this._onMouseUp);
    window.removeEventListener("resize", this._onResize);
    this.canvas.removeEventListener("contextmenu", this._onCtxMenu);
    this.canvas.removeEventListener("mousedown", this._onMouseDown);
    this.canvas.removeEventListener("dblclick", this._onDblRight);
    try {
      this.vfxTexture?.dispose();
      this.vfxSprite?.material?.dispose();
      this.renderer.dispose();
    } catch (_) {}
  }
}

window.AkenoVTuber3DEngine = AkenoVTuber3DEngine;
window.AKENO_3D_POSES = POSES_3D;
