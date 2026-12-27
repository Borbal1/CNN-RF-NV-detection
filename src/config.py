"""Central configuration for HDF5 keys, patch geometry, and defaults."""

from pathlib import Path

# HDF5 dataset keys in RTCS confocal microscopy scans
IMG_PATH = "/xy_scan/spatial_scan/photon_flux"
ANGLE_PATH = "/xy_scan/settings/angle"
BG_PATH = "/settings/min_background_level"
PIXEL_SIZE_NM_FALLBACK = 100.0

# Sample folders inside an RTCS_DATA directory
DEFAULT_SAMPLES = ("04A2", "06A1", "07C1", "07C2", "FH1", "04B1", "04B2")

# Patch geometry
PATCH_SIZE = 21
HALF_PATCH = PATCH_SIZE // 2

# Default relative project directories
DEFAULT_DATA_DIR = Path("data")
DEFAULT_MODELS_DIR = Path("models")
DEFAULT_OUTPUT_DIR = Path("outputs/figures")
