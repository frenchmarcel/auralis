import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { api, errorMessage, type CatalogObject, type Geometry, type MeshData, type Simulation } from '../api';
import { useApp } from '../AppContext';
import { loadCatalog, loadGeometry, loadMesh } from '../lib/cache';
import { layerColor } from '../lib/colors';
import { boundsOf, type Bounds } from '../lib/geom';
import { parseObjectLayer } from '../lib/objects';
import { surfaceKindFor, type SurfaceKind } from '../lib/surfaces';
import { initialLighting } from '../lib/visualLighting';
import { CutSlider, useViewLookState, ViewLookScene, ViewLookToolbar } from '../pages/editor/ViewLook';
import { PlacedObjects } from '../three/Objects';
import { ViewLookProvider } from '../three/Realistic';
import { LayerMeshes, SceneCanvas, type FrameRequest, type LayerStyle } from '../three/Scene';
import { VisualModel } from '../three/VisualModel';
import { Segmented, Spinner } from './ui';

/** What the scene children of a RoomView may need to know about the geometry drawn under them. */
export interface RoomViewInfo {
  bounds: Bounds;
  /** The surfaces write depth (realistic or shaded), so "through walls" has a meaning. */
  solid: boolean;
  realistic: boolean;
  topView: boolean;
}

type CameraMode = 'top' | '3d';

/**
 * The geometry of a simulation as the editor shows it, for the other pages: realistic look
 * (textures from the materials or chosen by hand), cut-away, isometric preset, the visual
 * model, and the shading choices. Markers, paths and the like are its children.
 */
export function RoomView({
  scope,
  geometryId,
  sim,
  topView = false,
  allowTopToggle = false,
  frame = null,
  showVisualObjects = true,
  styleOf,
  onPointerMissed,
  toolbar = true,
  toolbarExtra,
  className = '',
  children,
}: {
  /** Page whose look choices (shading, lights) this view remembers. */
  scope: string;
  geometryId: string | null;
  /** The simulation whose materials give the surface looks (null: looks from the layer names). */
  sim: Simulation | null;
  /** Plan view (orthographic, from above). */
  topView?: boolean;
  /** Offer Top / 3D in the toolbar (the Iso preset switches to 3D). */
  allowTopToggle?: boolean;
  frame?: FrameRequest | null;
  /** Placed objects drawn as their realistic models (otherwise as the solvers' proxies). */
  showVisualObjects?: boolean;
  /** Changes the style of a layer (highlights): `base` is the room view's own. */
  styleOf?: (name: string, base: LayerStyle) => LayerStyle;
  onPointerMissed?: (e: MouseEvent) => void;
  toolbar?: boolean;
  toolbarExtra?: ReactNode;
  className?: string;
  children?: ReactNode | ((info: RoomViewInfo) => ReactNode);
}) {
  const app = useApp();
  const [geometry, setGeometry] = useState<Geometry | null>(null);
  const [mesh, setMesh] = useState<MeshData | null>(null);
  const [catalog, setCatalog] = useState<Map<string, CatalogObject>>(new Map());
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    if (!geometryId) return;
    let cancelled = false;
    Promise.all([loadGeometry(geometryId), loadMesh(geometryId)])
      .then(([g, m]) => {
        if (cancelled) return;
        setGeometry(g);
        setMesh(m);
        setLoadError(null);
        if (g.objects?.length)
          loadCatalog()
            .then((c) => !cancelled && setCatalog(new Map(c.objects.map((o) => [o.id, o]))))
            .catch((e) => console.warn(`[Auralis] object catalogue unavailable: ${errorMessage(e)}`));
      })
      .catch((e) => !cancelled && setLoadError(errorMessage(e)));
    return () => {
      cancelled = true;
    };
  }, [geometryId]);

  const bounds = useMemo<Bounds | null>(() => (geometry ? boundsOf(geometry.bbox.min, geometry.bbox.max) : null), [geometry]);
  const look = useViewLookState({ geometry, sim, bounds, toast: app.toast, scope });

  const materialsById = useMemo(() => new Map((app.materials?.materials ?? []).map((m) => [m.id, m])), [app.materials]);
  const layerKind = useMemo(
    () => new Map((geometry?.layers ?? []).map((l) => [l.name, l.kind ?? (l.name.startsWith('obj:') ? 'object' : 'room')])),
    [geometry],
  );
  // Same colours as the editor: room layers first, then object layers.
  const colorByName = useMemo(() => {
    const names = geometry?.layers.map((l) => l.name) ?? [];
    const order = [...names.filter((n) => layerKind.get(n) !== 'object'), ...names.filter((n) => layerKind.get(n) === 'object')];
    return new Map(order.map((n, i) => [n, layerColor(i)]));
  }, [geometry, layerKind]);
  const surfaceByLayer = useMemo(() => {
    const out = new Map<string, SurfaceKind>();
    for (const l of geometry?.layers ?? []) out.set(l.name, surfaceKindFor(geometry?.surface_looks, materialsById.get(sim?.layers[l.name]?.material_id ?? ''), l.name).kind);
    return out;
  }, [geometry, sim?.layers, materialsById]);

  // The display-only .glb of the geometry, read-only here.
  const visual = geometry?.visual ?? null;
  const [modelOn, setModelOn] = useState(true);
  const [modelError, setModelError] = useState<string | null>(null);
  useEffect(() => setModelError(null), [visual?.uploaded]);
  const modelShown = !!visual && modelOn && !modelError;
  const opaqueLook = look.shading === 'realistic' || look.shading === 'shaded';
  const roomUnderModel = modelShown && opaqueLook;
  const lighting = useMemo(() => initialLighting(geometry?.id ?? null, visual), [geometry?.id, visual]);

  const baseStyle = useCallback(
    (name: string, i: number): LayerStyle => {
      const kind = layerKind.get(name);
      const st: LayerStyle = { color: colorByName.get(name) ?? layerColor(i), surface: surfaceByLayer.get(name), clip: kind !== 'object', pickable: false };
      if (kind === 'object') {
        const cid = parseObjectLayer(name)?.catalogId;
        const cat = cid ? catalog.get(cid) : undefined;
        if (showVisualObjects && cat?.visual && cat.visual_url) st.display = 'invisible';
      } else if (roomUnderModel) st.display = 'invisible';
      return st;
    },
    [layerKind, colorByName, surfaceByLayer, catalog, showVisualObjects, roomUnderModel],
  );
  const layerStyle = useCallback((name: string, i: number) => (styleOf ? styleOf(name, baseStyle(name, i)) : baseStyle(name, i)), [styleOf, baseStyle]);
  const capsInclude = useCallback(
    (n: string) => layerKind.get(n) !== 'object' && surfaceByLayer.get(n) !== 'opening' && !roomUnderModel,
    [layerKind, surfaceByLayer, roomUnderModel],
  );

  // Camera: plan view or 3D; the Iso preset is a 3D view.
  const [mode, setMode] = useState<CameraMode>(topView ? 'top' : '3d');
  useEffect(() => setMode(topView ? 'top' : '3d'), [topView]);
  const isTop = mode === 'top';
  const [frameReq, setFrameReq] = useState<FrameRequest | null>(frame);
  const frameKey = useRef(1_000_000);
  useEffect(() => {
    if (frame) setFrameReq(frame);
  }, [frame]);
  const isoTimer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(isoTimer.current), []);
  const iso = () => {
    if (!bounds) return;
    const req = () => setFrameReq({ center: bounds.center, radius: bounds.radius, key: ++frameKey.current, dir: [1, -1, 1] });
    if (isTop) {
      setMode('3d');
      // The 3D camera exists once the canvas is rebuilt.
      isoTimer.current = window.setTimeout(req, 200);
    } else req();
  };

  if (loadError) return <div className="room-view-msg small text-err">Could not load the model: {loadError}</div>;
  if (!geometry || !mesh || !bounds)
    return (
      <div className="room-view-msg">
        <Spinner />
      </div>
    );

  const info: RoomViewInfo = { bounds, solid: opaqueLook, realistic: look.realistic, topView: isTop };
  return (
    <div className={`room-view ${className}`}>
      <SceneCanvas
        key={mode}
        bounds={bounds}
        topView={isTop}
        frame={frameReq}
        showGizmo={false}
        realistic={look.realistic}
        postFx={look.postFx}
        shadows={look.realistic && look.options.shadows}
        onPointerMissed={onPointerMissed}
      >
        <ViewLookProvider value={look.context}>
          <ViewLookScene look={look} mesh={mesh} bounds={bounds} capsInclude={capsInclude} />
          <LayerMeshes mesh={mesh} shading={look.shading} pickable={false} styleOf={layerStyle} />
          {(geometry.objects?.length ?? 0) > 0 && <PlacedObjects objects={geometry.objects ?? []} catalog={catalog} showVisual={showVisualObjects} pickable={false} />}
          {modelShown && visual && (
            <VisualModel
              url={api.visualUrl(geometry.id, visual.uploaded)}
              transform={visual.transform}
              opacity={1}
              lighting={lighting}
              gizmo={null}
              onError={(msg) => {
                setModelError(msg);
                app.toast('warning', `The visual model could not be shown: ${msg}`);
              }}
            />
          )}
          {typeof children === 'function' ? children(info) : children}
        </ViewLookProvider>
      </SceneCanvas>
      {toolbar && (
        <div className="room-look-bar">
          {allowTopToggle && (
            <Segmented<CameraMode>
              value={mode}
              onChange={setMode}
              options={[
                { value: 'top', label: 'Top', title: 'Plan view from above' },
                { value: '3d', label: '3D', title: 'Orbit around the model' },
              ]}
            />
          )}
          <ViewLookToolbar look={look} onIso={iso} compact />
          {visual && (
            <button
              className={`btn btn-sm ${modelShown ? 'btn-on' : ''}`}
              onClick={() => setModelOn((o) => !o)}
              aria-pressed={modelShown}
              title={modelError ? `Visual model unavailable: ${modelError}` : `Visual model ${visual.filename} (display only); the room surfaces are hidden under it in the realistic and shaded looks`}
              disabled={!!modelError}
            >
              Model
            </button>
          )}
          {toolbarExtra}
        </div>
      )}
      {look.cutOn && <CutSlider look={look} bounds={bounds} />}
    </div>
  );
}
