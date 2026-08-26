"use client";

import React, { useEffect, useState, useRef, useMemo, Component, ErrorInfo, ReactNode } from "react";
import dynamic from "next/dynamic";
import {
  Layers,
  MapPin,
  Maximize2,
  Sliders,
  Split,
  Eye,
  EyeOff,
  Globe,
  Compass,
  Sparkles,
  SunMedium,
  Check,
  AlertTriangle,
  ZoomIn,
  ZoomOut,
  Crosshair,
} from "lucide-react";

// Dynamically import Leaflet components to avoid SSR errors
const MapContainer = dynamic(
  () => import("react-leaflet").then((mod) => mod.MapContainer),
  { ssr: false }
);
const TileLayer = dynamic(
  () => import("react-leaflet").then((mod) => mod.TileLayer),
  { ssr: false }
);
const ImageOverlay = dynamic(
  () => import("react-leaflet").then((mod) => mod.ImageOverlay),
  { ssr: false }
);
const Polygon = dynamic(
  () => import("react-leaflet").then((mod) => mod.Polygon),
  { ssr: false }
);
const Popup = dynamic(
  () => import("react-leaflet").then((mod) => mod.Popup),
  { ssr: false }
);
const Tooltip = dynamic(
  () => import("react-leaflet").then((mod) => mod.Tooltip),
  { ssr: false }
);

// Internal dynamic controller to use Leaflet's useMap hook safely
const MapViewController = dynamic(
  () =>
    import("react-leaflet").then((mod) => {
      const Controller = ({
        primaryBounds,
        featureBounds,
        center,
        zoom,
        autoFitEnabled = true,
      }: {
        primaryBounds: [[number, number], [number, number]] | null;
        featureBounds: [[number, number], [number, number]] | null;
        center: [number, number];
        zoom: number;
        autoFitEnabled?: boolean;
      }) => {
        const map = mod.useMap();
        const prevTargetRef = useRef<string>("");

        useEffect(() => {
          if (!map || !autoFitEnabled) return;

          try {
            if (primaryBounds) {
              const boundsKey = JSON.stringify(primaryBounds);
              if (prevTargetRef.current !== boundsKey) {
                prevTargetRef.current = boundsKey;
                map.fitBounds(primaryBounds, {
                  padding: [25, 25],
                  maxZoom: 16,
                  animate: true,
                });
              }
            } else if (featureBounds) {
              const boundsKey = JSON.stringify(featureBounds);
              if (prevTargetRef.current !== boundsKey) {
                prevTargetRef.current = boundsKey;
                map.fitBounds(featureBounds, {
                  padding: [30, 30],
                  maxZoom: 16,
                  animate: true,
                });
              }
            } else if (
              typeof center[0] === "number" &&
              !isNaN(center[0]) &&
              typeof center[1] === "number" &&
              !isNaN(center[1])
            ) {
              const centerKey = `${center[0]},${center[1]},${zoom}`;
              if (prevTargetRef.current !== centerKey) {
                prevTargetRef.current = centerKey;
                map.setView(center, zoom, { animate: true });
              }
            }
          } catch (err) {
            console.warn("MapViewController bounds fitting warning:", err);
          }
        }, [map, primaryBounds, featureBounds, center, zoom, autoFitEnabled]);

        return null;
      };
      return Controller;
    }),
  { ssr: false }
);

// Safe Map Error Boundary to catch any Leaflet internal layer/tile exceptions
interface ErrorBoundaryProps {
  children: ReactNode;
  fallback?: ReactNode;
}
interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage?: string;
}

class MapErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, errorMessage: error.message };
  }

  componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error("Leaflet Map Error Boundary caught:", error, errorInfo);
  }

  render() {
    if (this.state.hasError) {
      return (
        this.props.fallback || (
          <div className="w-full h-full min-h-[480px] rounded-xl bg-slate-950 border border-red-500/30 flex flex-col items-center justify-center text-slate-300 p-6 text-center">
            <AlertTriangle className="w-10 h-10 text-amber-400 mb-3" />
            <h4 className="text-sm font-semibold text-white">Geospatial Viewport Reset</h4>
            <p className="text-xs text-slate-400 max-w-sm mt-1 mb-4">
              The map encountered an invalid boundary or coordinate sequence. Click below to reload the viewport safely.
            </p>
            <button
              onClick={() => this.setState({ hasError: false })}
              className="px-3.5 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-white font-medium text-xs shadow-lg transition"
            >
              Reset Viewport
            </button>
          </div>
        )
      );
    }
    return this.props.children;
  }
}

export interface MapImageOverlay {
  id: string;
  url: string;
  bounds: [number, number, number, number]; // [minx, miny, maxx, maxy] -> [West, South, East, North]
  label: string;
  modality?: string;
  opacity?: number;
}

export interface MapSpatialFeature {
  type: string;
  id?: string;
  properties?: Record<string, any>;
  geometry?: {
    type: string;
    coordinates: any;
  };
}

interface SatelliteMapProps {
  center?: [number, number];
  zoom?: number;
  selectedAreaName?: string;
  imageOverlays?: MapImageOverlay[];
  detectedFeatures?: MapSpatialFeature[];
  activeComparisonMode?: "single" | "split" | "blend";
}

// Validation helpers to prevent unhandled NaN bounds / coordinate crashes
const isValidBounds = (b: any): b is [number, number, number, number] => {
  return (
    Array.isArray(b) &&
    b.length === 4 &&
    b.every((n) => typeof n === "number" && isFinite(n) && !isNaN(n)) &&
    b[0] < b[2] &&
    b[1] < b[3]
  );
};

const toLeafletBounds = (b: [number, number, number, number]): [[number, number], [number, number]] => {
  const [minx, miny, maxx, maxy] = b;
  return [
    [miny, minx], // South-West [lat, lon]
    [maxy, maxx], // North-East [lat, lon]
  ];
};

export default function SatelliteMap({
  center = [28.6139, 77.209],
  zoom = 6,
  selectedAreaName = "Target AOI",
  imageOverlays = [],
  detectedFeatures = [],
  activeComparisonMode = "single",
}: SatelliteMapProps) {
  const [mounted, setMounted] = useState(false);
  const [activeBaseLayer, setActiveBaseLayer] = useState<"satellite" | "dark" | "osm">("satellite");
  const [comparisonMode, setComparisonMode] = useState<"single" | "split" | "blend">(activeComparisonMode);
  
  // Interactive HUD Layer Controls
  const [rasterOpacity, setRasterOpacity] = useState<number>(0.75); // Default 75% for optimal basemap transparency
  const [showRasterOverlay, setShowRasterOverlay] = useState<boolean>(true); // Instant toggle switch
  const [splitSliderPos, setSplitSliderPos] = useState<number>(50);
  const [activeOverlayIndex, setActiveOverlayIndex] = useState<number>(0);
  const [hudCollapsed, setHudCollapsed] = useState<boolean>(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  useEffect(() => {
    setComparisonMode(activeComparisonMode);
  }, [activeComparisonMode]);

  // High-Resolution Basemap Tile Providers
  const baseLayers = {
    satellite: {
      url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      attribution: "Tiles &copy; Esri &mdash; Maxar, Earthstar Geographics, USDA, USGS",
      maxZoom: 19,
    },
    dark: {
      url: "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
      attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
      maxZoom: 19,
    },
    osm: {
      url: "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 19,
    },
  };

  // Safe Valid Overlays Filtering
  const validOverlays = useMemo(() => {
    return imageOverlays.filter(
      (overlay) => overlay && overlay.url && isValidBounds(overlay.bounds)
    );
  }, [imageOverlays]);

  const primaryOverlay = validOverlays[activeOverlayIndex] || validOverlays[0] || null;
  const secondaryOverlay = validOverlays.length > 1 ? validOverlays[1] : null;

  // Compute Primary Leaflet Bounds
  const primaryLeafletBounds = useMemo(() => {
    if (!primaryOverlay || !isValidBounds(primaryOverlay.bounds)) return null;
    return toLeafletBounds(primaryOverlay.bounds);
  }, [primaryOverlay]);

  // Compute Feature Union Bounds if no raster is loaded
  const featureLeafletBounds = useMemo(() => {
    if (detectedFeatures.length === 0) return null;
    let minLat = Infinity;
    let maxLat = -Infinity;
    let minLon = Infinity;
    let maxLon = -Infinity;
    let validPts = 0;

    detectedFeatures.forEach((feat) => {
      const coordsRaw = feat.geometry?.coordinates as any;
      if (!coordsRaw) return;
      const ring: any[] = Array.isArray(coordsRaw[0]) ? coordsRaw[0] : coordsRaw;
      if (Array.isArray(ring)) {
        ring.forEach((pt) => {
          if (Array.isArray(pt) && pt.length >= 2) {
            const lon = Number(pt[0]);
            const lat = Number(pt[1]);
            if (isFinite(lat) && isFinite(lon)) {
              if (lat < minLat) minLat = lat;
              if (lat > maxLat) maxLat = lat;
              if (lon < minLon) minLon = lon;
              if (lon > maxLon) maxLon = lon;
              validPts++;
            }
          }
        });
      }
    });

    if (validPts > 0 && minLat < maxLat && minLon < maxLon) {
      return [
        [minLat, minLon],
        [maxLat, maxLon],
      ] as [[number, number], [number, number]];
    }
    return null;
  }, [detectedFeatures]);

  // Safe Center Coordinates
  const safeCenter: [number, number] = useMemo(() => {
    const lat = typeof center[0] === "number" && isFinite(center[0]) ? center[0] : 28.6139;
    const lon = typeof center[1] === "number" && isFinite(center[1]) ? center[1] : 77.209;
    return [lat, lon];
  }, [center]);

  if (!mounted) {
    return (
      <div className="w-full h-full min-h-[500px] rounded-xl bg-slate-900/90 border border-slate-800 flex flex-col items-center justify-center text-slate-400">
        <Globe className="w-10 h-10 animate-spin text-sky-400 mb-3 opacity-60" />
        <p className="text-sm font-medium">Initializing Geospatial Viewport & Leaflet Engine...</p>
      </div>
    );
  }

  return (
    <MapErrorBoundary>
      <div className="relative w-full h-full min-h-[520px] rounded-xl overflow-hidden border border-slate-800 shadow-2xl bg-slate-950 flex flex-col">
        {/* ========================================================================= */}
        {/* FLOATING INTERACTIVE MAP HUD (Top Bar)                                   */}
        {/* ========================================================================= */}
        <div className="absolute top-3 left-3 right-3 z-[1000] flex flex-wrap items-start justify-between gap-2 pointer-events-none">
          {/* Left: Active AOI & Active Overlays Badge */}
          <div className="flex items-center gap-2 pointer-events-auto bg-slate-950/90 backdrop-blur-md px-3 py-1.5 rounded-xl border border-slate-700/80 shadow-2xl text-xs text-slate-200">
            <MapPin className="w-3.5 h-3.5 text-emerald-400 flex-shrink-0 animate-bounce" />
            <span className="font-bold text-white tracking-wide">{selectedAreaName}</span>
            {validOverlays.length > 0 && (
              <span className="px-2 py-0.5 rounded-md bg-sky-500/20 text-sky-300 font-mono text-[10px] border border-sky-500/40 flex items-center gap-1">
                <span className="w-1.5 h-1.5 rounded-full bg-sky-400 animate-ping" />
                {validOverlays.length} GeoTIFF Layer{validOverlays.length > 1 ? "s" : ""}
              </span>
            )}
          </div>

          {/* Right: Floating Layer Controls HUD (Opacity Slider, Show/Hide, Basemap) */}
          <div className="flex flex-col items-end gap-1.5 pointer-events-auto">
            {/* Top Row Controls: Basemap & Mode Toggle */}
            <div className="flex items-center gap-2 bg-slate-950/90 backdrop-blur-md p-1 rounded-xl border border-slate-700/80 shadow-2xl text-xs">
              {/* Basemap Selector */}
              <div className="flex items-center bg-slate-900/80 p-0.5 rounded-lg border border-slate-800">
                {(["satellite", "dark", "osm"] as const).map((layerKey) => (
                  <button
                    key={layerKey}
                    onClick={() => setActiveBaseLayer(layerKey)}
                    className={`px-2.5 py-1 rounded-md capitalize font-medium transition-all text-xs ${
                      activeBaseLayer === layerKey
                        ? "bg-sky-500 text-white font-semibold shadow-md shadow-sky-500/20"
                        : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/60"
                    }`}
                  >
                    {layerKey === "satellite" ? "Esri Satellite" : layerKey.toUpperCase()}
                  </button>
                ))}
              </div>

              {/* Dual Comparison Split/Blend Modes */}
              {validOverlays.length > 1 && (
                <div className="flex items-center gap-1 border-l border-slate-800 pl-1.5">
                  <button
                    onClick={() => setComparisonMode(comparisonMode === "split" ? "single" : "split")}
                    className={`flex items-center gap-1 px-2 py-1 rounded-md font-medium transition text-xs ${
                      comparisonMode === "split"
                        ? "bg-sky-500 text-white shadow-md shadow-sky-500/20"
                        : "text-slate-300 hover:bg-slate-800 hover:text-white"
                    }`}
                    title="Toggle Swipe Split Comparison"
                  >
                    <Split className="w-3.5 h-3.5" />
                    <span>Swipe</span>
                  </button>
                  <button
                    onClick={() => setComparisonMode(comparisonMode === "blend" ? "single" : "blend")}
                    className={`flex items-center gap-1 px-2 py-1 rounded-md font-medium transition text-xs ${
                      comparisonMode === "blend"
                        ? "bg-emerald-500 text-white shadow-md shadow-emerald-500/20"
                        : "text-slate-300 hover:bg-slate-800 hover:text-white"
                    }`}
                    title="Toggle Opacity Blend"
                  >
                    <Sliders className="w-3.5 h-3.5" />
                    <span>Blend</span>
                  </button>
                </div>
              )}
            </div>

            {/* Raster Layer Controls Card (Opacity Slider & Show/Hide Toggle) */}
            {primaryOverlay && (
              <div className="bg-slate-950/95 backdrop-blur-md px-3 py-2 rounded-xl border border-sky-500/40 shadow-2xl flex flex-col gap-2 min-w-[240px] animate-in fade-in slide-in-from-top-2 duration-300">
                <div className="flex items-center justify-between gap-2 border-b border-slate-800/80 pb-1.5">
                  <div className="flex items-center gap-1.5 text-slate-300 text-xs font-semibold">
                    <SunMedium className="w-3.5 h-3.5 text-sky-400" />
                    <span>Raster Overlay HUD</span>
                  </div>

                  {/* Show/Hide Toggle Switch Button */}
                  <button
                    onClick={() => setShowRasterOverlay(!showRasterOverlay)}
                    className={`flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-medium transition ${
                      showRasterOverlay
                        ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                        : "bg-slate-800 text-slate-400 border border-slate-700"
                    }`}
                    title="Toggle Raster Overlay Visibility"
                  >
                    {showRasterOverlay ? (
                      <>
                        <Eye className="w-3 h-3 text-emerald-400" />
                        <span>Visible</span>
                      </>
                    ) : (
                      <>
                        <EyeOff className="w-3 h-3 text-slate-400" />
                        <span>Hidden</span>
                      </>
                    )}
                  </button>
                </div>

                {/* Opacity Slider Control (0% to 100%, defaults to 75%) */}
                {showRasterOverlay && (
                  <div className="flex flex-col gap-1">
                    <div className="flex items-center justify-between text-[11px] font-mono">
                      <span className="text-slate-400">Layer Opacity:</span>
                      <span className="text-sky-300 font-bold">{Math.round(rasterOpacity * 100)}%</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-[10px] text-slate-500 font-mono">0%</span>
                      <input
                        type="range"
                        min="0"
                        max="1"
                        step="0.05"
                        value={rasterOpacity}
                        onChange={(e) => setRasterOpacity(Number(e.target.value))}
                        className="w-full accent-sky-400 h-1.5 bg-slate-800 rounded-lg cursor-pointer transition"
                      />
                      <span className="text-[10px] text-slate-500 font-mono">100%</span>
                    </div>
                    <p className="text-[9px] text-slate-400 font-sans italic mt-0.5">
                      Adjust transparency to reveal underlying high-res satellite ground truth.
                    </p>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* ========================================================================= */}
        {/* DUAL COMPARISON SWIPE SPLIT BAR (Bottom Center)                           */}
        {/* ========================================================================= */}
        {validOverlays.length > 1 && comparisonMode !== "single" && (
          <div className="absolute bottom-12 left-1/2 -translate-x-1/2 z-[1000] bg-slate-950/95 backdrop-blur-md px-4 py-2.5 rounded-2xl border border-sky-500/50 shadow-2xl flex items-center gap-3 text-xs text-slate-200">
            <span className="font-semibold text-sky-400 flex items-center gap-1.5">
              <Sparkles className="w-4 h-4" />
              {comparisonMode === "split" ? "Swipe Split Comparison:" : "Layer Blend Slider:"}
            </span>

            {comparisonMode === "split" ? (
              <div className="flex items-center gap-2.5">
                <span className="text-[11px] text-sky-300 font-mono font-medium">T1 / Optical</span>
                <input
                  type="range"
                  min="0"
                  max="100"
                  value={splitSliderPos}
                  onChange={(e) => setSplitSliderPos(Number(e.target.value))}
                  className="w-36 accent-sky-400 h-2 bg-slate-800 rounded-lg cursor-pointer"
                />
                <span className="text-[11px] text-purple-300 font-mono font-medium">
                  T2 / SAR ({splitSliderPos}%)
                </span>
              </div>
            ) : (
              <div className="flex items-center gap-2.5">
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={rasterOpacity}
                  onChange={(e) => setRasterOpacity(Number(e.target.value))}
                  className="w-36 accent-emerald-400 h-2 bg-slate-800 rounded-lg cursor-pointer"
                />
                <span className="text-[11px] text-emerald-400 font-mono font-bold">
                  {Math.round(rasterOpacity * 100)}% Blend
                </span>
              </div>
            )}
          </div>
        )}

        {/* ========================================================================= */}
        {/* MAIN LEAFLET MAP CONTAINER                                                */}
        {/* ========================================================================= */}
        <div className="flex-1 w-full h-full min-h-[500px] relative">
          <MapContainer
            center={safeCenter}
            zoom={zoom}
            scrollWheelZoom={true}
            className="w-full h-full min-h-[500px]"
          >
            {/* Smooth Dynamic Bounds Controller */}
            <MapViewController
              primaryBounds={primaryLeafletBounds}
              featureBounds={featureLeafletBounds}
              center={safeCenter}
              zoom={zoom}
            />

            {/* Base Tile Layer */}
            <TileLayer
              url={baseLayers[activeBaseLayer].url}
              attribution={baseLayers[activeBaseLayer].attribution}
              maxZoom={baseLayers[activeBaseLayer].maxZoom}
            />

            {/* Primary GeoTIFF Raster ImageOverlay */}
            {primaryOverlay && primaryLeafletBounds && showRasterOverlay && (
              <ImageOverlay
                url={primaryOverlay.url}
                bounds={primaryLeafletBounds}
                opacity={
                  comparisonMode === "blend"
                    ? 1.0 - rasterOpacity * 0.5
                    : comparisonMode === "split"
                    ? Math.max(0.2, (100 - splitSliderPos) / 100)
                    : rasterOpacity
                }
              />
            )}

            {/* Secondary GeoTIFF Raster ImageOverlay (Dual Comparison) */}
            {secondaryOverlay &&
              isValidBounds(secondaryOverlay.bounds) &&
              showRasterOverlay &&
              comparisonMode !== "single" && (
                <ImageOverlay
                  url={secondaryOverlay.url}
                  bounds={toLeafletBounds(secondaryOverlay.bounds)}
                  opacity={
                    comparisonMode === "blend" ? rasterOpacity : splitSliderPos / 100
                  }
                />
              )}

            {/* ===================================================================== */}
            {/* AI DETECTED SPATIAL GEOJSON POLYGONS & BOUNDING BOXES                */}
            {/* ===================================================================== */}
            {detectedFeatures.map((feature, idx) => {
              if (!feature || !feature.geometry || !feature.geometry.coordinates) return null;

              // Parse GeoJSON coordinates [[ [lon, lat], ... ]] -> Leaflet [[lat, lon], ...]
              const coordsRaw = feature.geometry.coordinates as any;
              const coordsRing: any[] = Array.isArray(coordsRaw[0]) ? coordsRaw[0] : coordsRaw;
              if (!Array.isArray(coordsRing) || coordsRing.length === 0) return null;

              const leafletPositions: [number, number][] = coordsRing
                .filter((pt) => Array.isArray(pt) && pt.length >= 2 && isFinite(pt[0]) && isFinite(pt[1]))
                .map((pt) => [Number(pt[1]), Number(pt[0])] as [number, number]);

              if (leafletPositions.length < 3) return null;

              const label = feature.properties?.label || "AI Target Feature";
              const isChange =
                label.toLowerCase().includes("change") ||
                label.toLowerCase().includes("transition") ||
                label.toLowerCase().includes("loss") ||
                label.toLowerCase().includes("growth");

              const primaryColor = isChange ? "#f59e0b" : "#06b6d4"; // Amber for Change, Neon Cyan for Grounding
              const confidenceRaw = feature.properties?.confidence || 0.962;
              const confidencePct = (confidenceRaw > 1 ? confidenceRaw : confidenceRaw * 100).toFixed(1);

              return (
                <Polygon
                  key={feature.id || `feature-${idx}`}
                  positions={leafletPositions}
                  pathOptions={{
                    color: primaryColor,
                    fillColor: primaryColor,
                    fillOpacity: isChange ? 0.22 : 0.18,
                    weight: 3,
                    dashArray: isChange ? "6, 6" : undefined,
                    className: isChange ? "satquery-neon-amber" : "satquery-neon-cyan",
                  }}
                >
                  {/* Interactive Permanent / Hover Badge Tooltip */}
                  <Tooltip
                    permanent
                    sticky
                    direction="top"
                    offset={[0, -10]}
                    className={isChange ? "satquery-map-tooltip-change" : "satquery-map-tooltip"}
                  >
                    <div className="flex flex-col gap-0.5">
                      <div className="flex items-center gap-1.5 font-bold text-white tracking-wide">
                        <Crosshair className={`w-3 h-3 ${isChange ? "text-amber-400" : "text-sky-400"}`} />
                        <span>Target: {label}</span>
                      </div>
                      <div className="flex items-center gap-2 font-mono text-[10px]">
                        <span className={isChange ? "text-amber-300" : "text-emerald-400"}>
                          Confidence: {confidencePct}%
                        </span>
                        {feature.properties?.change_pct && (
                          <span className="text-amber-300 font-semibold">
                            Delta: +{feature.properties.change_pct}%
                          </span>
                        )}
                      </div>
                    </div>
                  </Tooltip>

                  {/* Detailed Inspection Popup */}
                  <Popup>
                    <div className="text-slate-900 p-1 text-xs space-y-1.5 max-w-[240px]">
                      <div className="flex items-center justify-between border-b border-slate-200 pb-1">
                        <strong className="text-xs font-bold text-sky-800">{label}</strong>
                        <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-sky-100 text-sky-800 font-semibold">
                          {confidencePct}% Conf
                        </span>
                      </div>
                      {feature.properties?.spatial_extent && (
                        <p className="font-mono text-[10px] text-slate-600">
                          Extent: [{feature.properties.spatial_extent.map((n: number) => n.toFixed(4)).join(", ")}]
                        </p>
                      )}
                      {feature.properties?.details && (
                        <p className="text-[11px] text-slate-700 leading-snug">{feature.properties.details}</p>
                      )}
                    </div>
                  </Popup>
                </Polygon>
              );
            })}
          </MapContainer>
        </div>

        {/* ========================================================================= */}
        {/* BOTTOM COORDINATES & STATUS BAR                                           */}
        {/* ========================================================================= */}
        <div className="bg-slate-950 px-4 py-2 border-t border-slate-800 flex items-center justify-between text-[11px] text-slate-400">
          <div className="flex items-center gap-2">
            <Compass className="w-3.5 h-3.5 text-sky-400" />
            <span>
              AOI Extent Center: {safeCenter[0].toFixed(4)}°N, {safeCenter[1].toFixed(4)}°E
            </span>
          </div>

          <div className="flex items-center gap-4 font-mono text-[10px]">
            <span className="text-slate-400">
              Raster Opacity: <b className="text-sky-400">{showRasterOverlay ? `${Math.round(rasterOpacity * 100)}%` : "Hidden"}</b>
            </span>
            <span className="text-emerald-400 flex items-center gap-1">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
              Leaflet Canvas Active
            </span>
          </div>
        </div>
      </div>
    </MapErrorBoundary>
  );
}
