import React, { useEffect, useRef } from "react";
import * as THREE from "three";
import type { TileState } from "../types";

interface Props {
  tiles: TileState[];
  enabled: boolean;
  tileElementMap: React.MutableRefObject<Record<string, HTMLDivElement | null>>;
}

/**
 * Single-Context Three.js Scissor Overlay Renderer (Phase-1 Hardened):
 * - Lazy-loaded only when 3D HUD is turned ON
 * - Skips cam-less tiles (`!face_detected`) so frozen 0° wireframes never mislead
 * - Child-parented gaze cone driven by real `gaze_vec` + head Euler angles
 * - Handles WebGL context loss/restore & pauses rAF when document is hidden
 * - Uses `inset-0 w-full h-full` (zero Windows `100vw` horizontal scrollbar overflow)
 */
export const ThreeScissorHud: React.FC<Props> = ({ tiles, enabled, tileElementMap }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const tilesRef = useRef<TileState[]>(tiles);
  tilesRef.current = tiles;

  useEffect(() => {
    if (!enabled || !canvasRef.current) return;

    const canvas = canvasRef.current;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: "low-power" });
    } catch {
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setScissorTest(true);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 20);
    camera.position.set(0, 0.15, 3.1);

    const rigGroup = new THREE.Group();
    const headGeo = new THREE.IcosahedronGeometry(0.62, 1);
    const headMat = new THREE.MeshBasicMaterial({ color: 0x34d399, wireframe: true, transparent: true, opacity: 0.85 });
    const headMesh = new THREE.Mesh(headGeo, headMat);
    rigGroup.add(headMesh);

    // Attach gaze cone to headMesh so head rotation + independent eye gaze combine accurately
    const gazeGeo = new THREE.ConeGeometry(0.15, 0.68, 8);
    gazeGeo.rotateX(Math.PI / 2);
    const gazeMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.9 });
    const gazeMesh = new THREE.Mesh(gazeGeo, gazeMat);
    gazeMesh.position.set(0, 0.04, 0.9);
    headMesh.add(gazeMesh);

    const shoulderGeo = new THREE.BoxGeometry(1.5, 0.14, 0.22);
    const shoulderMat = new THREE.MeshBasicMaterial({ color: 0x64748b, wireframe: true, transparent: true, opacity: 0.7 });
    const shoulderMesh = new THREE.Mesh(shoulderGeo, shoulderMat);
    shoulderMesh.position.set(0, -0.88, 0);
    rigGroup.add(shoulderMesh);
    scene.add(rigGroup);

    let rafId = 0;
    let contextLost = false;

    const resize = () => {
      const w = Math.max(1, document.documentElement.clientWidth || window.innerWidth);
      const h = Math.max(1, document.documentElement.clientHeight || window.innerHeight);
      renderer.setSize(w, h, false);
    };
    resize();
    window.addEventListener("resize", resize);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      contextLost = true;
    };
    const onContextRestored = () => {
      contextLost = false;
      resize();
    };
    canvas.addEventListener("webglcontextlost", onContextLost, false);
    canvas.addEventListener("webglcontextrestored", onContextRestored, false);

    const renderFrame = () => {
      rafId = requestAnimationFrame(renderFrame);
      if (document.hidden || contextLost) return;

      const vw = document.documentElement.clientWidth || window.innerWidth;
      const vh = document.documentElement.clientHeight || window.innerHeight;
      renderer.setScissorTest(false);
      renderer.setClearColor(0x000000, 0);
      renderer.clear();
      renderer.setScissorTest(true);

      for (const tile of tilesRef.current) {
        if (!tile.overlay_enabled || !(tile.is_live || tile.is_replay_test) || !tile.overlay.face_detected) continue;
        const el = tileElementMap.current[tile.channel_id];
        if (!el) continue;
        const videoBox = el.querySelector<HTMLElement>("[data-video-box]");
        const rect = (videoBox || el).getBoundingClientRect();
        if (rect.bottom < 0 || rect.top > vh || rect.width < 120 || rect.height < 80) continue;

        const size = tile.size_tier === "hero" ? 80 : 54;
        // Avoid overlapping right-side DOM BUY/SELL panel when dom_roi occupies bottom-right!
        const dom = tile.overlay.dom_roi;
        const domOccupiesBottomRight = Boolean(dom && dom.length === 4 && dom[0] + dom[2] > 0.62 && dom[1] + dom[3] > 0.50);
        const x = domOccupiesBottomRight
          ? Math.round(rect.left + Math.max(8, (rect.width - size) * 0.5))
          : Math.round(rect.right - size - 8);
        const yFromTop = Math.round(rect.bottom - size - 8);
        const yGl = vh - yFromTop - size;
        if (x < 0 || yGl < 0 || x + size > vw || yGl + size > vh) continue;

        const euler = tile.overlay.head_euler_deg || [0, 0, 0];
        const pitchRad = THREE.MathUtils.degToRad(euler[0] || 0);
        const yawRad = THREE.MathUtils.degToRad(euler[1] || 0);
        const rollRad = THREE.MathUtils.degToRad(euler[2] || 0);
        headMesh.rotation.set(pitchRad, yawRad, rollRad);

        const gv = tile.overlay.gaze_vec;
        const gazeYaw = gv && gv.length >= 2 ? THREE.MathUtils.clamp(gv[0] * 0.45, -0.5, 0.5) : 0;
        const gazePitch = gv && gv.length >= 2 ? THREE.MathUtils.clamp(gv[1] * 0.35, -0.4, 0.4) : 0;
        gazeMesh.rotation.set(gazePitch, gazeYaw, 0);

        const leanZ = tile.action.state === "ORDER_CLICK" ? 0.35 : tile.action.state === "STALKING_ENTRY" ? 0.18 : 0.0;
        rigGroup.position.set(0, 0, leanZ);

        // Restrained amber for conflict/uncertain (zero neon magenta!)
        const col =
          tile.status_light === "conflict" || tile.congruence.level === "！"
            ? 0xf97316
            : tile.congruence.level === "LOW"
            ? 0xf43f5e
            : tile.congruence.level === "MEDIUM"
            ? 0xfbbf24
            : 0x34d399;
        headMat.color.setHex(col);
        shoulderMat.color.setHex(tile.action.state === "ORDER_CLICK" ? 0xf97316 : 0x64748b);

        renderer.setViewport(x, yGl, size, size);
        renderer.setScissor(x, yGl, size, size);
        renderer.render(scene, camera);
      }
    };

    rafId = requestAnimationFrame(renderFrame);
    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
      canvas.removeEventListener("webglcontextlost", onContextLost);
      canvas.removeEventListener("webglcontextrestored", onContextRestored);
      headGeo.dispose();
      headMat.dispose();
      gazeGeo.dispose();
      gazeMat.dispose();
      shoulderGeo.dispose();
      shoulderMat.dispose();
      renderer.dispose();
    };
  }, [enabled, tileElementMap]);

  if (!enabled) return null;
  return (
    <canvas
      ref={canvasRef}
      className="pointer-events-none fixed inset-0 z-20 h-full w-full"
    />
  );
};

export default ThreeScissorHud;
