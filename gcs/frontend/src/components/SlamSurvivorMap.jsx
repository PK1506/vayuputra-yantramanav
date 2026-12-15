import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";

const MAX_SURVIVORS = 6;
const CELL = 2.5;
const GRID_MIN_X = 8;
const GRID_MAX_X = 92;
const GRID_MIN_Y = 10;
const GRID_MAX_Y = 90;

const BUILDING_ROOMS = [
  { id: "R1", door: "D1", x: 10, y: 13, width: 27, height: 35, labelX: 22, labelY: 27 },
  { id: "R2", door: "D2", x: 63, y: 13, width: 27, height: 35, labelX: 76, labelY: 27 },
  { id: "R3", door: "D3", x: 10, y: 50, width: 27, height: 37, labelX: 22, labelY: 66 },
  { id: "R4", door: "D4", x: 63, y: 50, width: 27, height: 37, labelX: 76, labelY: 66 },
  { id: "R5", door: "D5", x: 40, y: 38, width: 20, height: 20, labelX: 50, labelY: 47 },
];

const BUILDING_DOORS = [
  { id: "D1", x: 34, y: 63, width: 6, height: 3, labelX: 37, labelY: 61.5 },
  { id: "D2", x: 60, y: 63, width: 6, height: 3, labelX: 63, labelY: 61.5 },
  { id: "D3", x: 34, y: 46, width: 6, height: 3, labelX: 37, labelY: 44.5 },
  { id: "D4", x: 60, y: 46, width: 6, height: 3, labelX: 63, labelY: 44.5 },
  { id: "D5", x: 47.5, y: 55.5, width: 5, height: 3.5, labelX: 50, labelY: 54 },
];

const WALL_SEGMENTS = [
  { x: 8, y: 10, w: 84, h: 2.2 },
  { x: 8, y: 87.8, w: 37, h: 2.2 },
  { x: 55, y: 87.8, w: 37, h: 2.2 },
  { x: 8, y: 10, w: 2.2, h: 80 },
  { x: 89.8, y: 10, w: 2.2, h: 80 },
  { x: 10, y: 48, w: 27, h: 2 },
  { x: 36, y: 13, w: 2, h: 32 },
  { x: 36, y: 50, w: 2, h: 12 },
  { x: 36, y: 67, w: 2, h: 20 },
  { x: 63, y: 48, w: 27, h: 2 },
  { x: 62, y: 13, w: 2, h: 32 },
  { x: 62, y: 50, w: 2, h: 12 },
  { x: 62, y: 67, w: 2, h: 20 },
  { x: 40, y: 38, w: 20, h: 2 },
  { x: 40, y: 38, w: 2, h: 20 },
  { x: 58, y: 38, w: 2, h: 20 },
  { x: 40, y: 56, w: 7, h: 2 },
  { x: 53, y: 56, w: 7, h: 2 },
];

const BUILDING_OBSTACLES = [
  { id: "OBS-1", x: 18, y: 29, width: 5, height: 5 },
  { id: "OBS-2", x: 77, y: 30, width: 5, height: 5 },
  { id: "OBS-3", x: 18, y: 67, width: 6, height: 5 },
  { id: "OBS-4", x: 75, y: 68, width: 5, height: 6 },
];

const PLANNED_ROUTE_POINTS = [
  [49, 86],
  [49, 65],
  [37, 65],
  [23, 25],
  [37, 65],
  [63, 65],
  [72, 25],
  [63, 65],
  [37, 48],
  [25, 69],
  [37, 48],
  [63, 48],
  [72, 69],
  [63, 48],
  [49, 48],
  [49, 38],
  [49, 48],
  [49, 90],
];

const MIN_ZOOM = 0.7;
const MAX_ZOOM = 3.2;

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function formatCoord(value) {
  const num = Number(value);
  return Number.isFinite(num) ? `${num.toFixed(2)} m` : "N/A";
}

function rectsOverlap(ax, ay, aw, ah, bx, by, bw, bh) {
  return ax < bx + bw && ax + aw > bx && ay < by + bh && ay + ah > by;
}

// Unified projection: 3D isometric (viewMode === "3D") or 2D top-down (viewMode === "2D")
function projectPoint(x, y, z, viewMode) {
  if (viewMode === "2D") {
    return {
      px: 20 + x,
      py: y,
    };
  }
  const dx = x - 50;
  const dy = y - 50;
  return {
    px: 70 + (dx - dy) * 0.72,
    py: 53 + (dx + dy) * 0.36 - z,
  };
}

function toPoints(coords) {
  return coords.map(({ px, py }) => `${px.toFixed(2)},${py.toFixed(2)}`).join(" ");
}

function rectPoints(x, y, w, h, z, viewMode) {
  return toPoints([
    projectPoint(x, y, z, viewMode),
    projectPoint(x + w, y, z, viewMode),
    projectPoint(x + w, y + h, z, viewMode),
    projectPoint(x, y + h, z, viewMode),
  ]);
}

function VoxelCell({ x, y, size, z, type, viewMode }) {
  const palette =
    type === "wall"
      ? { top: "#ef4444", left: "#b91c1c", right: "#7f1d1d", stroke: "#fca5a5" }
      : { top: "#facc15", left: "#ca8a04", right: "#854d0e", stroke: "#fef08a" };

  if (viewMode === "2D") {
    return (
      <polygon
        points={rectPoints(x, y, size, size, 0, "2D")}
        fill={palette.top}
        stroke={palette.stroke}
        strokeWidth="0.16"
        opacity="0.9"
      />
    );
  }

  const p10 = projectPoint(x + size, y, 0, "3D");
  const p11 = projectPoint(x + size, y + size, 0, "3D");
  const p01 = projectPoint(x, y + size, 0, "3D");

  const t00 = projectPoint(x, y, z, "3D");
  const t10 = projectPoint(x + size, y, z, "3D");
  const t11 = projectPoint(x + size, y + size, z, "3D");
  const t01 = projectPoint(x, y + size, z, "3D");

  return (
    <g>
      <polygon
        points={toPoints([p01, p11, t11, t01])}
        fill={palette.left}
        stroke={palette.stroke}
        strokeWidth="0.14"
        strokeLinejoin="round"
      />
      <polygon
        points={toPoints([p10, p11, t11, t10])}
        fill={palette.right}
        stroke={palette.stroke}
        strokeWidth="0.14"
        strokeLinejoin="round"
      />
      <polygon
        points={toPoints([t00, t10, t11, t01])}
        fill={palette.top}
        stroke={palette.stroke}
        strokeWidth="0.14"
        strokeLinejoin="round"
      />
    </g>
  );
}

function SlamSurvivorMap({
  telemetry,
  drone,
  travelPath = [],
  rooms = [],
  detectedSurvivors = [],
  scannedRooms = [],
  currentRoom = "-",
  missionState = "READY",
  lastMapUpdate = null,
}) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const [viewMode, setViewMode] = useState("3D"); // "3D" | "2D"

  const [showGrid, setShowGrid] = useState(true);
  const [showOccupancy, setShowOccupancy] = useState(true);
  const [showDronePath, setShowDronePath] = useState(true);
  const [showSurvivors, setShowSurvivors] = useState(true);

  const [selectedSurvivorId, setSelectedSurvivorId] = useState(null);
  const [popoverOpen, setPopoverOpen] = useState(false);

  const dragOriginRef = useRef(null);
  const svgRef = useRef(null);

  // Live SLAM / RTAB-Map occupancy grid topic is not yet published by backend;
  // live ROS 2 pose is used when ros2_connected is true, otherwise static demo layout.
  const hasLiveSlamMap = false;
  const hasLiveRos2 = Boolean(telemetry?.ros2_connected);

  // Use actual detectedSurvivors when mission/live detections exist;
  // in static READY state with no detections yet, fall back to existing sample data (S3 in R3, S5 in R5).
  const survivors = useMemo(() => {
    if (detectedSurvivors.length > 0) {
      return detectedSurvivors.slice(0, MAX_SURVIVORS).map((item) => ({
        id: item.id,
        room: item.room || item.roomId || "-",
        x: Number(item.x),
        y: Number(item.y),
        confidence: item.confidence ?? null,
        status: item.status || "CONFIRMED",
        timestamp: item.timestamp || null,
        isSample: false,
      }));
    }

    if (missionState === "READY") {
      return rooms
        .filter((room) => room.survivor)
        .slice(0, MAX_SURVIVORS)
        .map((room) => ({
          id: `S${room.id.replace("R", "")}`,
          room: room.id,
          x: Number(room.x),
          y: Number(room.y),
          confidence: null,
          status: "DETECTED",
          timestamp: null,
          isSample: true,
        }));
    }

    return [];
  }, [detectedSurvivors, missionState, rooms]);

  const selectedSurvivor = useMemo(() => {
    if (!selectedSurvivorId) {
      return survivors[0] || null;
    }
    return survivors.find((s) => s.id === selectedSurvivorId) || survivors[0] || null;
  }, [survivors, selectedSurvivorId]);

  useEffect(() => {
    if (!selectedSurvivor) {
      setPopoverOpen(false);
    }
  }, [selectedSurvivor]);

  const activeDronePose = useMemo(() => {
    const isSimRunning = missionState !== "READY";
    if (!isSimRunning && hasLiveRos2) {
      const localX = Number(telemetry?.x ?? 0);
      const localY = Number(telemetry?.y ?? 0);
      return {
        x: clamp(49 + localX * 2, 10, 90),
        y: clamp(86 - localY * 2, 12, 90),
        heading: Number(telemetry?.heading ?? 0),
        source: "ROS 2 LOCAL",
      };
    }
    return {
      x: Number(drone?.x ?? 49),
      y: Number(drone?.y ?? 86),
      heading: Number(isSimRunning ? drone?.heading ?? 0 : telemetry?.heading ?? drone?.heading ?? 0),
      source: isSimRunning ? "MISSION SIM" : "STATIC DEMO",
    };
  }, [missionState, hasLiveRos2, telemetry?.x, telemetry?.y, telemetry?.heading, drone?.x, drone?.y, drone?.heading]);

  const exploredRoomSet = useMemo(() => {
    const set = new Set(scannedRooms);
    if (currentRoom && currentRoom !== "-") {
      set.add(currentRoom);
    }
    detectedSurvivors.forEach((s) => {
      if (s.room) set.add(s.room);
    });
    if (missionState === "READY" && detectedSurvivors.length === 0) {
      set.add("R3");
      set.add("R5");
    }
    return set;
  }, [scannedRooms, currentRoom, detectedSurvivors, missionState]);

  // Build discretized SLAM voxel occupancy grid (explored floor voxels, wall voxels, obstacle voxels, point cloud)
  const voxelGrid = useMemo(() => {
    const floorVoxels = [];
    const solidVoxels = [];
    const pointCloud = [];

    for (let x = GRID_MIN_X; x < GRID_MAX_X; x += CELL) {
      for (let y = GRID_MIN_Y; y < GRID_MAX_Y; y += CELL) {
        const cx = x + CELL * 0.5;
        const cy = y + CELL * 0.5;

        const isWall = WALL_SEGMENTS.some((w) =>
          rectsOverlap(x, y, CELL, CELL, w.x, w.y, w.w, w.h)
        );
        const isObstacle =
          !isWall &&
          BUILDING_OBSTACLES.some((o) =>
            rectsOverlap(x, y, CELL, CELL, o.x, o.y, o.width, o.height)
          );

        const inCorridor = cx >= 37 && cx <= 63 && cy >= 12 && cy <= 88;
        const room = BUILDING_ROOMS.find(
          (r) => cx >= r.x && cx <= r.x + r.width && cy >= r.y && cy <= r.y + r.height
        );
        const isExplored = inCorridor || (room && exploredRoomSet.has(room.id));

        if (isWall) {
          solidVoxels.push({
            key: `w-${x}-${y}`,
            x,
            y,
            z: 3.4,
            type: "wall",
            order: x + y,
          });
          if ((Math.round(x / CELL) + Math.round(y / CELL)) % 2 === 0) {
            pointCloud.push({ key: `pc-${x}-${y}`, x: cx, y: cy, z: 3.6, color: "#22d3ee" });
          }
        } else if (isObstacle) {
          solidVoxels.push({
            key: `o-${x}-${y}`,
            x,
            y,
            z: 2.3,
            type: "obstacle",
            order: x + y,
          });
          pointCloud.push({ key: `pco-${x}-${y}`, x: cx, y: cy, z: 2.5, color: "#fde047" });
        } else if (isExplored) {
          floorVoxels.push({ key: `f-${x}-${y}`, x, y });
        }
      }
    }

    // Painter's algorithm sort for clean 3D isometric occlusion
    solidVoxels.sort((a, b) => a.order - b.order);

    return { floorVoxels, solidVoxels, pointCloud };
  }, [exploredRoomSet]);

  const gridLines = useMemo(() => {
    const lines = [];
    for (let v = -10; v <= 110; v += 5) {
      const a = projectPoint(v, -10, 0, viewMode);
      const b = projectPoint(v, 110, 0, viewMode);
      lines.push({ key: `gx-${v}`, x1: a.px, y1: a.py, x2: b.px, y2: b.py, major: v % 15 === 0 });
      const c = projectPoint(-10, v, 0, viewMode);
      const d = projectPoint(110, v, 0, viewMode);
      lines.push({ key: `gy-${v}`, x1: c.px, y1: c.py, x2: d.px, y2: d.py, major: v % 15 === 0 });
    }
    return lines;
  }, [viewMode]);

  const plannedPathPoints = useMemo(
    () =>
      toPoints(
        PLANNED_ROUTE_POINTS.map(([px, py]) =>
          projectPoint(px, py, viewMode === "3D" ? 1.1 : 0, viewMode)
        )
      ),
    [viewMode]
  );

  const travelledPathPoints = useMemo(
    () =>
      toPoints(
        travelPath.map(([px, py]) =>
          projectPoint(px, py, viewMode === "3D" ? 1.3 : 0, viewMode)
        )
      ),
    [travelPath, viewMode]
  );

  const handleZoomIn = useCallback(() => {
    setZoom((prev) => clamp(Number((prev + 0.25).toFixed(2)), MIN_ZOOM, MAX_ZOOM));
  }, []);

  const handleZoomOut = useCallback(() => {
    setZoom((prev) => clamp(Number((prev - 0.25).toFixed(2)), MIN_ZOOM, MAX_ZOOM));
  }, []);

  const handleResetView = useCallback(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  const handleFitMap = useCallback(() => {
    setZoom(1.08);
    setPan({ x: 0, y: 0 });
  }, []);

  const handleWheel = useCallback((event) => {
    event.preventDefault();
    const delta = event.deltaY < 0 ? 0.15 : -0.15;
    setZoom((prev) => clamp(Number((prev + delta).toFixed(2)), MIN_ZOOM, MAX_ZOOM));
  }, []);

  const handlePointerDown = useCallback(
    (event) => {
      if (event.target.closest("[data-survivor-marker='true']")) {
        return;
      }
      setIsPanning(true);
      dragOriginRef.current = {
        clientX: event.clientX,
        clientY: event.clientY,
        panX: pan.x,
        panY: pan.y,
      };
    },
    [pan.x, pan.y]
  );

  const handlePointerMove = useCallback((event) => {
    if (!dragOriginRef.current || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const scaleFactor = 100 / Math.min(rect.width, rect.height);
    const dx = (event.clientX - dragOriginRef.current.clientX) * scaleFactor;
    const dy = (event.clientY - dragOriginRef.current.clientY) * scaleFactor;
    setPan({
      x: clamp(dragOriginRef.current.panX + dx, -55, 55),
      y: clamp(dragOriginRef.current.panY + dy, -55, 55),
    });
  }, []);

  const handlePointerUp = useCallback(() => {
    dragOriginRef.current = null;
    setIsPanning(false);
  }, []);

  const handleSelectSurvivor = useCallback((survivor) => {
    setSelectedSurvivorId(survivor.id);
    setPopoverOpen(true);
  }, []);

  const svgTransform = `translate(${70 + pan.x} ${50 + pan.y}) scale(${zoom}) translate(-70 -50)`;

  const displayLocalX =
    hasLiveRos2 || missionState === "READY" ? Number(telemetry?.x ?? 0) : activeDronePose.x;
  const displayLocalY =
    hasLiveRos2 || missionState === "READY" ? Number(telemetry?.y ?? 0) : activeDronePose.y;
  const displayHeading =
    hasLiveRos2 || missionState === "READY"
      ? Number(telemetry?.heading ?? 0)
      : activeDronePose.heading;

  const headingRad = ((activeDronePose.heading - 90) * Math.PI) / 180;
  const droneZ = viewMode === "3D" ? 3.2 : 0;
  const droneFloor = projectPoint(activeDronePose.x, activeDronePose.y, 0, viewMode);
  const droneTop = projectPoint(activeDronePose.x, activeDronePose.y, droneZ, viewMode);
  const noseFloor = projectPoint(
    activeDronePose.x + Math.cos(headingRad) * 6.5,
    activeDronePose.y + Math.sin(headingRad) * 6.5,
    0,
    viewMode
  );
  const fovLeft = projectPoint(
    activeDronePose.x + Math.cos(headingRad - 0.45) * 12,
    activeDronePose.y + Math.sin(headingRad - 0.45) * 12,
    0,
    viewMode
  );
  const fovRight = projectPoint(
    activeDronePose.x + Math.cos(headingRad + 0.45) * 12,
    activeDronePose.y + Math.sin(headingRad + 0.45) * 12,
    0,
    viewMode
  );
  const droneNose = projectPoint(
    activeDronePose.x + Math.cos(headingRad) * 3.4,
    activeDronePose.y + Math.sin(headingRad) * 3.4,
    droneZ,
    viewMode
  );
  const droneWingL = projectPoint(
    activeDronePose.x + Math.cos(headingRad + 2.45) * 2.5,
    activeDronePose.y + Math.sin(headingRad + 2.45) * 2.5,
    droneZ,
    viewMode
  );
  const droneWingR = projectPoint(
    activeDronePose.x + Math.cos(headingRad - 2.45) * 2.5,
    activeDronePose.y + Math.sin(headingRad - 2.45) * 2.5,
    droneZ,
    viewMode
  );

  const origin0 = projectPoint(49, 86, 0, viewMode);
  const originX = projectPoint(57, 86, 0, viewMode);
  const originY = projectPoint(49, 78, 0, viewMode);
  const originZ = projectPoint(49, 86, viewMode === "3D" ? 6 : 0, viewMode);
  const entryLabelPos = projectPoint(49, 86, 0.2, viewMode);
  const exitLabelPos = projectPoint(52, 91.5, 0.2, viewMode);

  return (
    <section className="slam-page" aria-label="Survivor Localisation SLAM Map">
      {/* HEADER */}
      <header className="slam-header">
        <div className="slam-header-title">
          <span className="live-dot cyan" />
          <div>
            <h2>SURVIVOR LOCALISATION | SLAM MAP</h2>
            <span>
              ROS 2 RViz 3D VOXEL OCCUPANCY GRID · GPS-DENIED INDOOR LOCALISATION ({MAX_SURVIVORS} MAX SLOTS)
            </span>
          </div>
        </div>

        <div className="slam-toolbar" role="toolbar" aria-label="Map controls">
          <button
            type="button"
            className={`slam-btn toggle ${viewMode === "3D" ? "active" : ""}`}
            onClick={() => setViewMode("3D")}
            aria-pressed={viewMode === "3D"}
          >
            3D ISO
          </button>
          <button
            type="button"
            className={`slam-btn toggle ${viewMode === "2D" ? "active" : ""}`}
            onClick={() => setViewMode("2D")}
            aria-pressed={viewMode === "2D"}
          >
            2D TOP
          </button>

          <span className="slam-toolbar-sep" aria-hidden="true" />

          <button type="button" className="slam-btn" onClick={handleZoomIn} title="Zoom In">
            + ZOOM IN
          </button>
          <button type="button" className="slam-btn" onClick={handleZoomOut} title="Zoom Out">
            − ZOOM OUT
          </button>
          <button type="button" className="slam-btn" onClick={handleResetView} title="Reset View">
            ↺ RESET VIEW
          </button>
          <button type="button" className="slam-btn" onClick={handleFitMap} title="Fit Map">
            ⊡ FIT MAP
          </button>

          <span className="slam-toolbar-sep" aria-hidden="true" />

          <button
            type="button"
            className={`slam-btn toggle ${showGrid ? "active" : ""}`}
            onClick={() => setShowGrid((v) => !v)}
            aria-pressed={showGrid}
          >
            GRID
          </button>
          <button
            type="button"
            className={`slam-btn toggle ${showOccupancy ? "active" : ""}`}
            onClick={() => setShowOccupancy((v) => !v)}
            aria-pressed={showOccupancy}
          >
            OCCUPANCY
          </button>
          <button
            type="button"
            className={`slam-btn toggle ${showDronePath ? "active" : ""}`}
            onClick={() => setShowDronePath((v) => !v)}
            aria-pressed={showDronePath}
          >
            DRONE PATH
          </button>
          <button
            type="button"
            className={`slam-btn toggle ${showSurvivors ? "active" : ""}`}
            onClick={() => setShowSurvivors((v) => !v)}
            aria-pressed={showSurvivors}
          >
            SURVIVOR MARKERS
          </button>
        </div>
      </header>

      {/* MAIN AREA + RIGHT SIDEBAR */}
      <div className="slam-workspace">
        <div
          className={`slam-map-stage ${isPanning ? "panning" : ""}`}
          onWheel={handleWheel}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={handlePointerUp}
        >
          <div className="slam-demo-banner" role="status">
            <span className="slam-demo-tag">
              {hasLiveSlamMap ? "LIVE SLAM OCCUPANCY STREAM" : "MAP DATA UNAVAILABLE"}
            </span>
            <span className="slam-demo-sub">
              {hasLiveSlamMap
                ? "LIVE ROS 2 / RTAB-Map VOXEL OCCUPANCY"
                : "STATIC 3D VOXEL DEMONSTRATION · SIMULATED TOPOLOGY (NOT LIVE SLAM)"}
            </span>
          </div>

          <div className="slam-zoom-badge">
            {viewMode === "3D" ? "3D VOXEL" : "2D GRID"} · {Math.round(zoom * 100)}%
          </div>

          <svg
            ref={svgRef}
            viewBox="0 0 140 100"
            preserveAspectRatio="xMidYMid meet"
            className="slam-svg"
            role="img"
            aria-label="3D Voxel SLAM Indoor Occupancy Map with rooms R1 through R5 and survivor markers"
          >
            <defs>
              <linearGradient id="slam-fov-grad" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.34" />
                <stop offset="100%" stopColor="#22d3ee" stopOpacity="0.03" />
              </linearGradient>
            </defs>

            <g transform={svgTransform}>
              {/* Deep dark RViz background */}
              <rect x="-80" y="-80" width="300" height="260" fill="#03070e" />

              {/* Metric occupancy ground grid */}
              {showGrid && (
                <g className="slam-grid-layer">
                  {gridLines.map((line) => (
                    <line
                      key={line.key}
                      x1={line.x1}
                      y1={line.y1}
                      x2={line.x2}
                      y2={line.y2}
                      stroke={line.major ? "#1a3552" : "#0b1a2c"}
                      strokeWidth={line.major ? "0.22" : "0.12"}
                    />
                  ))}
                  {/* RViz Origin Axes */}
                  <line x1={origin0.px} y1={origin0.py} x2={originX.px} y2={originX.py} stroke="#ef4444" strokeWidth="0.45" />
                  <line x1={origin0.px} y1={origin0.py} x2={originY.px} y2={originY.py} stroke="#22c55e" strokeWidth="0.45" />
                  {viewMode === "3D" && (
                    <line x1={origin0.px} y1={origin0.py} x2={originZ.px} y2={originZ.py} stroke="#38bdf8" strokeWidth="0.45" />
                  )}
                </g>
              )}

              {/* Unexplored base footprint */}
              <polygon
                points={rectPoints(8, 10, 84, 80, 0, viewMode)}
                fill="#050b14"
                stroke="#18324b"
                strokeWidth="0.35"
              />

              {/* Explored occupancy floor voxels */}
              {showOccupancy &&
                voxelGrid.floorVoxels.map((cell) => (
                  <polygon
                    key={cell.key}
                    points={rectPoints(cell.x, cell.y, CELL, CELL, 0, viewMode)}
                    fill="#0d2942"
                    stroke="#163e60"
                    strokeWidth="0.12"
                    opacity="0.88"
                  />
                ))}

              {/* Room labels (R1 - R5) & status */}
              {BUILDING_ROOMS.map((room) => {
                const isExplored = exploredRoomSet.has(room.id);
                const isScanning = currentRoom === room.id && missionState === "IN_PROGRESS";
                const labelPos = projectPoint(room.labelX, room.labelY, 0.2, viewMode);
                return (
                  <g key={room.id}>
                    <text x={labelPos.px} y={labelPos.py} textAnchor="middle" className="slam-room-label">
                      {room.id}
                    </text>
                    <text x={labelPos.px} y={labelPos.py + 2.5} textAnchor="middle" className="slam-room-sub">
                      {isScanning ? "SCANNING" : isExplored ? "EXPLORED" : "UNEXPLORED"}
                    </text>
                  </g>
                );
              })}

              {/* Doors D1 - D5 */}
              {BUILDING_DOORS.map((door) => {
                const lp = projectPoint(door.labelX, door.labelY, 0.25, viewMode);
                return (
                  <g key={door.id}>
                    <polygon
                      points={rectPoints(door.x, door.y, door.width, door.height, 0.15, viewMode)}
                      fill="#06b6d4"
                      stroke="#cffafe"
                      strokeWidth="0.2"
                    />
                    <text x={lp.px} y={lp.py} textAnchor="middle" className="slam-door-label">
                      {door.id}
                    </text>
                  </g>
                );
              })}

              {/* Entry & Exit pads */}
              <g>
                <polygon
                  points={rectPoints(46.5, 84.5, 5, 3, 0.2, viewMode)}
                  fill="#22c55e"
                  stroke="#ecfdf5"
                  strokeWidth="0.22"
                />
                <text x={entryLabelPos.px + 4.5} y={entryLabelPos.py + 0.5} className="slam-gate-label">
                  ENTRY
                </text>
              </g>
              <g>
                <polygon
                  points={rectPoints(46, 89, 6, 2.5, 0.2, viewMode)}
                  fill="#10b981"
                  stroke="#ecfdf5"
                  strokeWidth="0.22"
                />
                <text x={exitLabelPos.px + 3} y={exitLabelPos.py + 1} className="slam-gate-label">
                  EXIT
                </text>
              </g>

              {/* 3D SLAM Voxel Walls & Obstacles (painter-sorted) */}
              {voxelGrid.solidVoxels.map((voxel) => (
                <VoxelCell
                  key={voxel.key}
                  x={voxel.x}
                  y={voxel.y}
                  size={CELL}
                  z={voxel.z}
                  type={voxel.type}
                  viewMode={viewMode}
                />
              ))}

              {/* Reconstructed LiDAR Point Cloud samples */}
              {showOccupancy &&
                voxelGrid.pointCloud.map((pt) => {
                  const p = projectPoint(pt.x, pt.y, viewMode === "3D" ? pt.z : 0, viewMode);
                  return (
                    <circle
                      key={pt.key}
                      cx={p.px}
                      cy={p.py}
                      r="0.32"
                      fill={pt.color}
                      opacity="0.72"
                    />
                  );
                })}

              {/* Drone navigation trajectory */}
              {showDronePath && (
                <g>
                  <polyline points={plannedPathPoints} className="slam-planned-path" />
                  {travelledPathPoints && (
                    <polyline points={travelledPathPoints} className="slam-travelled-path" />
                  )}
                </g>
              )}

              {/* Drone current position + orientation */}
              <g>
                <polygon points={toPoints([droneFloor, fovLeft, fovRight])} fill="url(#slam-fov-grad)" />
                <ellipse
                  cx={droneFloor.px}
                  cy={droneFloor.py}
                  rx="2.3"
                  ry={viewMode === "3D" ? "1.15" : "2.3"}
                  fill="rgba(56, 189, 248, 0.25)"
                  stroke="#38bdf8"
                  strokeWidth="0.25"
                />
                <line
                  x1={droneFloor.px}
                  y1={droneFloor.py}
                  x2={noseFloor.px}
                  y2={noseFloor.py}
                  stroke="#22d3ee"
                  strokeWidth="0.45"
                  strokeDasharray="0.9 0.6"
                />
                {viewMode === "3D" && (
                  <line
                    x1={droneFloor.px}
                    y1={droneFloor.py}
                    x2={droneTop.px}
                    y2={droneTop.py}
                    stroke="#38bdf8"
                    strokeWidth="0.35"
                    opacity="0.7"
                  />
                )}
                <polygon
                  points={toPoints([droneNose, droneWingL, droneTop, droneWingR])}
                  fill="#38bdf8"
                  stroke="#ffffff"
                  strokeWidth="0.4"
                  strokeLinejoin="round"
                />
              </g>

              {/* Survivor RED circular markers (S1-S6) with coordinates */}
              {showSurvivors &&
                survivors.map((survivor) => {
                  const isSelected = selectedSurvivor?.id === survivor.id;
                  const floorPt = projectPoint(survivor.x, survivor.y, 0, viewMode);
                  const pinPt = projectPoint(survivor.x, survivor.y, viewMode === "3D" ? 3.2 : 0, viewMode);
                  return (
                    <g
                      key={survivor.id}
                      data-survivor-marker="true"
                      className="slam-survivor-node"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleSelectSurvivor(survivor);
                      }}
                      role="button"
                      tabIndex={0}
                      aria-label={`Survivor ${survivor.id} in ${survivor.room}`}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          handleSelectSurvivor(survivor);
                        }
                      }}
                    >
                      <ellipse
                        cx={floorPt.px}
                        cy={floorPt.py}
                        rx="1.8"
                        ry={viewMode === "3D" ? "0.9" : "1.8"}
                        fill="rgba(239, 68, 68, 0.25)"
                        stroke="#ef4444"
                        strokeWidth="0.25"
                      />
                      {viewMode === "3D" && (
                        <line
                          x1={floorPt.px}
                          y1={floorPt.py}
                          x2={pinPt.px}
                          y2={pinPt.py}
                          stroke="#fca5a5"
                          strokeWidth="0.35"
                        />
                      )}
                      <circle
                        cx={pinPt.px}
                        cy={pinPt.py}
                        r={isSelected ? "4.2" : "3.2"}
                        fill="rgba(239, 68, 68, 0.22)"
                        stroke={isSelected ? "#fca5a5" : "#ef4444"}
                        strokeWidth={isSelected ? "0.5" : "0.32"}
                      />
                      <circle
                        cx={pinPt.px}
                        cy={pinPt.py}
                        r="2.0"
                        fill="#ef4444"
                        stroke="#ffffff"
                        strokeWidth="0.45"
                      />
                      <text x={pinPt.px + 3.2} y={pinPt.py - 0.5} className="slam-survivor-tag">
                        {survivor.id} · {survivor.room}
                      </text>
                      <text x={pinPt.px + 3.2} y={pinPt.py + 2.1} className="slam-survivor-coords">
                        ({survivor.x.toFixed(1)}, {survivor.y.toFixed(1)})
                      </text>
                    </g>
                  );
                })}
            </g>
          </svg>

          {/* Compact floating survivor details popover on marker click */}
          {popoverOpen && selectedSurvivor && (
            <div className="slam-marker-popover" role="dialog" aria-label={`Survivor ${selectedSurvivor.id} details`}>
              <div className="slam-popover-head">
                <div>
                  <span className="live-dot red" />
                  <strong>
                    {selectedSurvivor.id} · ROOM {selectedSurvivor.room}
                  </strong>
                </div>
                <button
                  type="button"
                  className="slam-popover-close"
                  onClick={() => setPopoverOpen(false)}
                  aria-label="Close survivor details"
                >
                  ×
                </button>
              </div>
              <div className="slam-popover-grid">
                <span>
                  STATUS
                  <b className={selectedSurvivor.status === "CONFIRMED" ? "ok" : "warn"}>
                    {selectedSurvivor.status}
                  </b>
                </span>
                <span>
                  CONFIDENCE
                  <b>
                    {selectedSurvivor.confidence != null
                      ? `${Number(selectedSurvivor.confidence).toFixed(1)}%`
                      : "N/A (SAMPLE)"}
                  </b>
                </span>
                <span>
                  LOCAL X
                  <b>{formatCoord(selectedSurvivor.x)}</b>
                </span>
                <span>
                  LOCAL Y
                  <b>{formatCoord(selectedSurvivor.y)}</b>
                </span>
              </div>
              <div className="slam-popover-foot">
                {selectedSurvivor.timestamp
                  ? `DETECTED AT ${selectedSurvivor.timestamp}`
                  : "STATIC SAMPLE LOCALISATION ENTRY"}
              </div>
            </div>
          )}

          {/* Legend */}
          <div className="slam-legend">
            <span>
              <i className="leg-box unexplored" />
              UNEXPLORED
            </span>
            <span>
              <i className="leg-box explored" />
              EXPLORED
            </span>
            <span>
              <i className="leg-box wall-voxel" />
              WALL VOXEL
            </span>
            <span>
              <i className="leg-box obstacle" />
              OBSTACLE
            </span>
            <span>
              <i className="leg-box path" />
              PATH
            </span>
            <span>
              <i className="leg-box drone" />
              DRONE
            </span>
            <span>
              <i className="leg-box survivor" />
              SURVIVOR
            </span>
          </div>
        </div>

        {/* RIGHT-SIDE COMPACT PANEL */}
        <aside className="slam-sidebar" aria-label="Telemetry and survivor summary">
          <div className="slam-side-card">
            <div className="slam-side-title">UAV POSE & HEADING</div>
            <div className="slam-pose-grid">
              <div>
                <span>LOCAL X</span>
                <strong>{formatCoord(displayLocalX)}</strong>
              </div>
              <div>
                <span>LOCAL Y</span>
                <strong>{formatCoord(displayLocalY)}</strong>
              </div>
              <div>
                <span>HEADING</span>
                <strong>{Number(displayHeading).toFixed(0)}°</strong>
              </div>
              <div>
                <span>SOURCE</span>
                <strong>{activeDronePose.source}</strong>
              </div>
            </div>
          </div>

          <div className="slam-side-card">
            <div className="slam-side-header">
              <span className="slam-side-title">SURVIVORS DETECTED</span>
              <span className="slam-count-badge">
                {survivors.length} / {MAX_SURVIVORS}
              </span>
            </div>

            <div className="slam-survivor-list">
              {survivors.length === 0 ? (
                <div className="slam-empty-note">
                  NO CONFIRMED DETECTIONS YET ({missionState})
                </div>
              ) : (
                survivors.map((survivor) => {
                  const active = selectedSurvivor?.id === survivor.id;
                  return (
                    <button
                      type="button"
                      key={survivor.id}
                      className={`slam-survivor-row ${active ? "active" : ""}`}
                      onClick={() => handleSelectSurvivor(survivor)}
                    >
                      <div className="slam-row-left">
                        <span className="slam-red-dot" />
                        <strong>{survivor.id}</strong>
                        <span className="slam-row-room">{survivor.room}</span>
                      </div>
                      <span
                        className={`slam-status-tag ${
                          survivor.status === "CONFIRMED" ? "confirmed" : "detected"
                        }`}
                      >
                        {survivor.status}
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          </div>

          <div className="slam-side-card slam-selected-card">
            <div className="slam-side-title">SELECTED SURVIVOR INFO</div>
            {selectedSurvivor ? (
              <div className="slam-selected-grid">
                <div>
                  <span>SURVIVOR ID</span>
                  <strong>{selectedSurvivor.id}</strong>
                </div>
                <div>
                  <span>ROOM NUMBER</span>
                  <strong>{selectedSurvivor.room}</strong>
                </div>
                <div>
                  <span>LOCAL X</span>
                  <strong>{formatCoord(selectedSurvivor.x)}</strong>
                </div>
                <div>
                  <span>LOCAL Y</span>
                  <strong>{formatCoord(selectedSurvivor.y)}</strong>
                </div>
                <div>
                  <span>CONFIDENCE</span>
                  <strong>
                    {selectedSurvivor.confidence != null
                      ? `${Number(selectedSurvivor.confidence).toFixed(1)}%`
                      : "N/A"}
                  </strong>
                </div>
                <div>
                  <span>STATUS</span>
                  <strong
                    className={
                      selectedSurvivor.status === "CONFIRMED" ? "text-green" : "text-amber"
                    }
                  >
                    {selectedSurvivor.status}
                  </strong>
                </div>
              </div>
            ) : (
              <div className="slam-empty-note">CLICK A RED SURVIVOR MARKER ON THE MAP</div>
            )}
          </div>
        </aside>
      </div>

      {/* BOTTOM STATUS BAR */}
      <footer className="slam-statusbar" aria-label="SLAM and ROS 2 map status">
        <div className="slam-stat-item">
          <span>SLAM STATUS</span>
          <strong className={hasLiveSlamMap ? "text-green" : "text-amber"}>
            {hasLiveSlamMap ? "ACTIVE" : "STANDBY (DEMO LAYOUT)"}
          </strong>
        </div>
        <div className="slam-stat-item">
          <span>MAP STATUS</span>
          <strong className={hasLiveSlamMap ? "text-green" : "text-red"}>
            {hasLiveSlamMap ? "LIVE OCCUPANCY" : "MAP DATA UNAVAILABLE"}
          </strong>
        </div>
        <div className="slam-stat-item">
          <span>ROS 2 CONNECTION</span>
          <strong className={hasLiveRos2 ? "text-green" : "text-red"}>
            {hasLiveRos2 ? "CONNECTED" : "OFFLINE"}
          </strong>
        </div>
        <div className="slam-stat-item">
          <span>LAST MAP UPDATE</span>
          <strong>{lastMapUpdate || "NO LIVE SLAM DATA"}</strong>
        </div>
      </footer>
    </section>
  );
}

export default memo(SlamSurvivorMap);
