"use client";

import React, { useEffect, useState, useRef } from "react";
import dynamic from "next/dynamic";
import {
  Layers,
  MapPin,
  Maximize2,
  Sliders,
  Split,
  Eye,
  Globe,
  Compass,
  Sparkles,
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
const Rectangle = dynamic(
  () => import("react-leaflet").then((mod) => mod.Rectangle),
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

export interface MapImageOverlay {
  id: string;
  url: string;
  bounds: [number, number, number, number]; // [minx, miny, maxx, maxy] -> [W, S, E, N]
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
    coordinates: number[][][] | number[][][][];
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

export default function SatelliteMap({
  center = [28.6139, 77.2090],
  zoom = 6,
  selectedAreaName = "Target AOI",
  imageOverlays = [],
  detectedFeatures = [],
  activeComparisonMode = "single",
}: SatelliteMapProps) {
  const [mounted, setMounted] = useState(false);
  const [activeBaseLayer, setActiveBaseLayer] = useState<"satellite" | "dark" | "osm">("satellite");
  const [comparisonMode, setComparisonMode] = useState<"single" | "split" | "blend">(activeComparisonMode);
  const [splitSliderPos, setSplitSliderPos] = useState<number>(50);
  const [layerOpacity, setLayerOpacity] = useState<number>(0.9);
  const [activeOverlayIndex, setActiveOverlayIndex] = useState<number>(0);

  useEffect(() => {
    setMounted(true);
  }, []);

  useEffect(() => {
    setComparisonMode(activeComparisonMode);
  }, [activeComparisonMode]);

  if (!mounted) {
    return (
      <div className="w-full h-full min-h-[480px] rounded-xl bg-slate-900/90 border border-slate-800 flex flex-col items-center justify-center text-slate-400">
        <Globe className="w-10 h-10 animate-spin text-sky-400 mb-3 opacity-60" />
        <p className="text-sm font-medium">Initializing Geospatial Viewport & Leaflet Engine...</p>
      </div>
    );
  }

  // Base tile sources
  const baseLayers = {
    satellite: {
      url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      attribution: "Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ",
    },
    dark: {
      url: "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
      attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
    },
    osm: {
      url: "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
      attribution: "&copy; OpenStreetMap contributors",
    },
  };

  // Convert bounding box [minx, miny, maxx, maxy] -> Leaflet LatLngBounds [[south, west], [north, east]]
  const toLeafletBounds = (b: [number, number, number, number]): [[number, number], [number, number]] => {
    const [minx, miny, maxx, maxy] = b;
    return [
      [miny, minx],
      [maxy, maxx],
    ];
  };

  const primaryOverlay = imageOverlays[activeOverlayIndex] || imageOverlays[0];
  const secondaryOverlay = imageOverlays.length > 1 ? imageOverlays[1] : null;

  return (
    <div className="relative w-full h-full min-h-[500px] rounded-xl overflow-hidden border border-slate-800 shadow-2xl bg-slate-950 flex flex-col">
      {/* Top Map Control Overlay Bar */}
      <div className="absolute top-3 left-3 right-3 z-[1000] flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        {/* Left: Active AOI & Overlay Pill */}
        <div className="flex items-center gap-2 pointer-events-auto bg-slate-950/85 backdrop-blur-md px-3 py-1.5 rounded-lg border border-slate-700/80 shadow-lg text-xs text-slate-200">
          <MapPin className="w-3.5 h-3.5 text-emerald-400 flex-shrink-0" />
          <span className="font-semibold">{selectedAreaName}</span>
          {imageOverlays.length > 0 && (
            <span className="px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-300 font-mono text-[10px] border border-sky-500/30">
              {imageOverlays.length} Raster Overlay{imageOverlays.length > 1 ? "s" : ""}
            </span>
          )}
        </div>

        {/* Right: Layer Switcher & Dual Comparison Mode */}
        <div className="flex items-center gap-2 pointer-events-auto">
          {imageOverlays.length > 1 && (
            <div className="flex items-center gap-1 bg-slate-950/85 backdrop-blur-md p-1 rounded-lg border border-slate-700/80 shadow-lg text-xs">
              <button
                onClick={() => setComparisonMode(comparisonMode === "split" ? "single" : "split")}
                className={`flex items-center gap-1 px-2 py-1 rounded font-medium transition ${
                  comparisonMode === "split"
                    ? "bg-sky-500 text-white"
                    : "text-slate-300 hover:bg-slate-800 hover:text-white"
                }`}
                title="Toggle dual comparison split"
              >
                <Split className="w-3.5 h-3.5" />
                <span>Swipe Split</span>
              </button>

              <button
                onClick={() => setComparisonMode(comparisonMode === "blend" ? "single" : "blend")}
                className={`flex items-center gap-1 px-2 py-1 rounded font-medium transition ${
                  comparisonMode === "blend"
                    ? "bg-emerald-500 text-white"
                    : "text-slate-300 hover:bg-slate-800 hover:text-white"
                }`}
                title="Toggle opacity blend"
              >
                <Sliders className="w-3.5 h-3.5" />
                <span>Blend</span>
              </button>
            </div>
          )}

          {/* Base Layer Switcher */}
          <div className="flex items-center bg-slate-950/85 backdrop-blur-md p-1 rounded-lg border border-slate-700/80 shadow-lg text-xs">
            {(["satellite", "dark", "osm"] as const).map((layerKey) => (
              <button
                key={layerKey}
                onClick={() => setActiveBaseLayer(layerKey)}
                className={`px-2.5 py-1 rounded capitalize font-medium transition ${
                  activeBaseLayer === layerKey
                    ? "bg-slate-800 text-sky-400 font-semibold"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {layerKey}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Dual Comparison Controls (Slider / Opacity) Bar */}
      {imageOverlays.length > 1 && comparisonMode !== "single" && (
        <div className="absolute bottom-12 left-1/2 -translate-x-1/2 z-[1000] bg-slate-950/90 backdrop-blur-md px-4 py-2 rounded-xl border border-sky-500/40 shadow-2xl flex items-center gap-3 text-xs text-slate-200">
          <span className="font-semibold text-sky-400 flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5" />
            {comparisonMode === "split" ? "Swipe Split Comparison:" : "Layer Blend Opacity:"}
          </span>

          {comparisonMode === "split" ? (
            <div className="flex items-center gap-2">
              <span className="text-[11px] text-slate-400 font-mono">T1 / Optical</span>
              <input
                type="range"
                min="0"
                max="100"
                value={splitSliderPos}
                onChange={(e) => setSplitSliderPos(Number(e.target.value))}
                className="w-32 accent-sky-500 cursor-pointer"
              />
              <span className="text-[11px] text-slate-400 font-mono">T2 / SAR ({splitSliderPos}%)</span>
            </div>
          ) : (
            <div className="flex items-center gap-2">
              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={layerOpacity}
                onChange={(e) => setLayerOpacity(Number(e.target.value))}
                className="w-32 accent-emerald-500 cursor-pointer"
              />
              <span className="text-[11px] text-emerald-400 font-mono">{Math.round(layerOpacity * 100)}%</span>
            </div>
          )}
        </div>
      )}

      {/* Main Map Container */}
      <div className="flex-1 w-full h-full min-h-[500px] relative">
        <MapContainer
          center={center}
          zoom={zoom}
          scrollWheelZoom={true}
          className="w-full h-full min-h-[500px]"
        >
          <TileLayer
            url={baseLayers[activeBaseLayer].url}
            attribution={baseLayers[activeBaseLayer].attribution}
          />

          {/* Render Primary ImageOverlay */}
          {primaryOverlay && (
            <ImageOverlay
              url={primaryOverlay.url}
              bounds={toLeafletBounds(primaryOverlay.bounds)}
              opacity={comparisonMode === "blend" ? 1.0 - layerOpacity * 0.5 : 0.92}
            />
          )}

          {/* Render Secondary ImageOverlay in Dual Mode */}
          {secondaryOverlay && comparisonMode !== "single" && (
            <ImageOverlay
              url={secondaryOverlay.url}
              bounds={toLeafletBounds(secondaryOverlay.bounds)}
              opacity={comparisonMode === "blend" ? layerOpacity : (splitSliderPos / 100)}
            />
          )}

          {/* Dynamically Render AI Detected Spatial GeoJSON Polygons / Bounding Boxes */}
          {detectedFeatures.map((feature, idx) => {
            if (!feature.geometry || !feature.geometry.coordinates) return null;
            
            // Extract coordinates for polygon [[ [lon, lat], ... ]] -> Leaflet LatLng [[lat, lon], ...]
            const coordsRaw = feature.geometry.coordinates as any;
            const coordsRing: any[] = Array.isArray(coordsRaw[0]) ? coordsRaw[0] : coordsRaw;
            const leafletPositions: [number, number][] = coordsRing
              .filter((pt) => Array.isArray(pt) && pt.length >= 2)
              .map((pt) => [Number(pt[1]), Number(pt[0])] as [number, number]);

            if (leafletPositions.length === 0) return null;
            
            const isChange = feature.properties?.label?.toLowerCase().includes("change");
            const color = isChange ? "#f59e0b" : "#38bdf8"; // Amber for changes, Cyan for targets

            return (
              <Polygon
                key={feature.id || idx}
                positions={leafletPositions}
                pathOptions={{
                  color: color,
                  fillColor: color,
                  fillOpacity: 0.25,
                  weight: 2.5,
                  dashArray: isChange ? "6, 6" : undefined,
                }}
              >
                <Tooltip sticky direction="top" className="bg-slate-900 text-slate-100 border-slate-700">
                  <div className="text-xs p-1">
                    <strong className="block text-sky-400">{feature.properties?.label || "AI Target Feature"}</strong>
                    {feature.properties?.confidence && (
                      <span className="text-[10px] text-emerald-400">
                        Confidence: {(feature.properties.confidence * 100).toFixed(1)}%
                      </span>
                    )}
                  </div>
                </Tooltip>
                <Popup>
                  <div className="text-slate-900 p-1 text-xs space-y-1">
                    <strong className="text-sm font-bold block text-sky-700">
                      {feature.properties?.label || "Localized Feature"}
                    </strong>
                    {feature.properties?.confidence && (
                      <p>Confidence Score: <b>{(feature.properties.confidence * 100).toFixed(1)}%</b></p>
                    )}
                    {feature.properties?.area_ha && (
                      <p>Surface Area: <b>{feature.properties.area_ha} ha</b></p>
                    )}
                    {feature.properties?.geographic_bbox && (
                      <p className="font-mono text-[10px] text-slate-600">
                        BBox: [{feature.properties.geographic_bbox.join(", ")}]
                      </p>
                    )}
                  </div>
                </Popup>
              </Polygon>
            );
          })}
        </MapContainer>
      </div>

      {/* Bottom Coordinates & Scale Bar */}
      <div className="bg-slate-950 px-4 py-1.5 border-t border-slate-800 flex items-center justify-between text-[11px] text-slate-400">
        <div className="flex items-center gap-2">
          <Compass className="w-3.5 h-3.5 text-sky-400" />
          <span>Viewport Center: {center[0].toFixed(4)}°N, {center[1].toFixed(4)}°E</span>
        </div>
        <div className="flex items-center gap-3 font-mono text-[10px]">
          <span>Zoom: {zoom}</span>
          <span className="text-emerald-400">● Live Canvas Active</span>
        </div>
      </div>
    </div>
  );
}
