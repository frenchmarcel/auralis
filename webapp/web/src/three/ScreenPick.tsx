import { useEffect, type MutableRefObject } from 'react';
import { useThree } from '@react-three/fiber';
import * as THREE from 'three';
import type { Vec3 } from '../api';

/** Index of the point drawn nearest to a client position (within maxPx), or null. */
export type ScreenPicker = (clientX: number, clientY: number, points: Vec3[], maxPx: number) => number | null;

/**
 * Inside a Canvas: lets the page find which marker lies under the pointer from outside
 * the 3D scene (an HTML drag and drop over the canvas has no 3D pointer event).
 */
export function ScreenPickBridge({ pickRef }: { pickRef: MutableRefObject<ScreenPicker | null> }) {
  const camera = useThree((s) => s.camera);
  const gl = useThree((s) => s.gl);
  useEffect(() => {
    const v = new THREE.Vector3();
    pickRef.current = (cx, cy, points, maxPx) => {
      const r = gl.domElement.getBoundingClientRect();
      let best: number | null = null;
      let bestD = maxPx;
      points.forEach((p, i) => {
        v.set(p[0], p[1], p[2]).project(camera);
        if (v.z < -1 || v.z > 1) return;
        const d = Math.hypot(r.left + ((v.x + 1) / 2) * r.width - cx, r.top + ((1 - v.y) / 2) * r.height - cy);
        if (d <= bestD) {
          bestD = d;
          best = i;
        }
      });
      return best;
    };
    return () => {
      pickRef.current = null;
    };
  }, [camera, gl, pickRef]);
  return null;
}
