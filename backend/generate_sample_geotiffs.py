import os
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_bounds

def generate_sample_geotiffs():
    samples_dir = Path("c:/AntiGravity/SATQUERY/backend/data/samples")
    samples_dir.mkdir(parents=True, exist_ok=True)
    print(f"Creating sample GeoTIFF files in: {samples_dir}")

    # 1. Delhi Airport Optical (4 bands: R, G, B, NIR)
    bounds_delhi = (77.05, 28.52, 77.15, 28.59)
    width, height = 512, 512
    transform_delhi = from_bounds(*bounds_delhi, width, height)
    
    # Synthetic multispectral data (Airport runway + terminal + vegetation)
    band_r = np.random.randint(1200, 2500, (height, width), dtype=np.uint16)
    band_g = np.random.randint(1400, 2800, (height, width), dtype=np.uint16)
    band_b = np.random.randint(1100, 2200, (height, width), dtype=np.uint16)
    band_nir = np.random.randint(2500, 4500, (height, width), dtype=np.uint16) # Higher NIR for vegetation
    
    # Add distinct runway strip
    band_r[220:260, 100:420] = 800
    band_g[220:260, 100:420] = 850
    band_b[220:260, 100:420] = 900
    band_nir[220:260, 100:420] = 750

    p_delhi = samples_dir / "delhi_airport_optical.tif"
    with rasterio.open(
        p_delhi,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=4,
        dtype=np.uint16,
        crs="EPSG:4326",
        transform=transform_delhi,
    ) as dst:
        dst.write(band_r, 1)
        dst.write(band_g, 2)
        dst.write(band_b, 3)
        dst.write(band_nir, 4)
    print(f"[OK] Created: {p_delhi.name}")

    # 2. SF Bay 2023 Optical Baseline (T1)
    bounds_sf = (-122.48, 37.72, -122.36, 37.82)
    transform_sf = from_bounds(*bounds_sf, width, height)
    
    sf_r_2023 = np.random.randint(1500, 3000, (height, width), dtype=np.uint16)
    sf_g_2023 = np.random.randint(1800, 3200, (height, width), dtype=np.uint16)
    sf_b_2023 = np.random.randint(1300, 2600, (height, width), dtype=np.uint16)
    sf_nir_2023 = np.random.randint(3500, 5000, (height, width), dtype=np.uint16) # Dense vegetation
    
    p_sf_2023 = samples_dir / "sf_bay_2023_optical.tif"
    with rasterio.open(
        p_sf_2023,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=4,
        dtype=np.uint16,
        crs="EPSG:4326",
        transform=transform_sf,
    ) as dst:
        dst.write(sf_r_2023, 1)
        dst.write(sf_g_2023, 2)
        dst.write(sf_b_2023, 3)
        dst.write(sf_nir_2023, 4)
    print(f"[OK] Created: {p_sf_2023.name}")

    # 3. SF Bay 2024 Optical Post-Event (T2 - Urban expansion / vegetation loss)
    sf_r_2024 = sf_r_2023.copy()
    sf_g_2024 = sf_g_2023.copy()
    sf_b_2024 = sf_b_2023.copy()
    sf_nir_2024 = sf_nir_2023.copy()
    
    # Simulate new urban construction sector (high RGB reflectance, low NIR)
    sf_r_2024[150:300, 180:350] = 4200
    sf_g_2024[150:300, 180:350] = 4100
    sf_b_2024[150:300, 180:350] = 3900
    sf_nir_2024[150:300, 180:350] = 1200 # Vegetation replaced by concrete

    p_sf_2024 = samples_dir / "sf_bay_2024_optical.tif"
    with rasterio.open(
        p_sf_2024,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=4,
        dtype=np.uint16,
        crs="EPSG:4326",
        transform=transform_sf,
    ) as dst:
        dst.write(sf_r_2024, 1)
        dst.write(sf_g_2024, 2)
        dst.write(sf_b_2024, 3)
        dst.write(sf_nir_2024, 4)
    print(f"[OK] Created: {p_sf_2024.name}")

    # 4. Assam Brahmaputra SAR Radar (1 band: Float32 backscatter sigma0)
    bounds_assam = (91.68, 26.12, 91.82, 26.24)
    transform_assam = from_bounds(*bounds_assam, width, height)
    
    # SAR backscatter (dB scale typically -25 to +5 dB)
    sar_band = np.random.normal(loc=-12.0, scale=3.5, size=(height, width)).astype(np.float32)
    # Calm water body (specular reflection, low backscatter < -22 dB)
    sar_band[250:480, 0:512] = np.random.normal(loc=-24.0, scale=1.5, size=(230, 512)).astype(np.float32)
    # Metallic / urban double-bounce (> +2 dB)
    sar_band[120:180, 200:260] = np.random.normal(loc=4.5, scale=1.0, size=(60, 60)).astype(np.float32)

    p_assam_sar = samples_dir / "assam_brahmaputra_sar.tif"
    with rasterio.open(
        p_assam_sar,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=np.float32,
        crs="EPSG:4326",
        transform=transform_assam,
    ) as dst:
        dst.write(sar_band, 1)
    print(f"[OK] Created: {p_assam_sar.name}")

    print("\nAll sample GeoTIFF rasters successfully generated!")

if __name__ == "__main__":
    generate_sample_geotiffs()
