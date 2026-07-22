import numpy as np
import osipy
from osipy.common.io import discover_dicom, load_dicom_series
from osipy.common.types import Modality

# Load challenge dataset
# DCE datapath
dicom_path = "real_data/ChallengeDICOMData/Clinical_Data/Clinical_P1/Visit1/09-15-1904-BRAINRESEARCH-89964/"

series = discover_dicom(dicom_path)

for s in series:
    print(
        f"{s.description!r:30s} "
        f"role={s.role_hint:14s} "
        f"shape={s.rows}x{s.columns}  "
        f"tpi={s.n_temporal_positions}  "
        f"FA={s.flip_angle}"
    )


vfa_series = [s for s in series if s.role_hint == "vfa"]
vfa_data = load_dicom_series(vfa_series)

# Load DCE-MRI data (returns PerfusionDataset)
dce_series = next(s for s in series if s.role_hint == "dynamic")
dce_data = load_dicom_series(dce_series, modality=Modality.DCE)


# Define acquisition parameters
flip_angles = [5, 10, 15, 20, 25, 30]  # degrees
tr = 4.8  # Repetition time in ms

# DCE timing
n_timepoints = dce_data.shape[-1]
temporal_resolution = 3.5  # seconds between frames
time = np.arange(n_timepoints) * temporal_resolution

print(f"DCE data shape: {dce_data.shape}")
print(f"VFA data shape: {vfa_data.shape}")
print(f"Time points: {n_timepoints}, spanning {time[-1]:.1f} seconds")


# Set acquisition parameters on VFA dataset so compute_t1_map has what it needs
from osipy.dce import DCEAcquisitionParams

vfa_data.acquisition_params = DCEAcquisitionParams(tr=tr, flip_angles=flip_angles)

# Compute T1 map using Variable Flip Angle method
t1_result = osipy.compute_t1_map(vfa_data, method="vfa")

# The result is a T1MappingResult with t1_map (ParameterMap) and quality_mask
t1_values = t1_result.t1_map.values
t1_quality = t1_result.quality_mask

print(f"T1 map shape: {t1_values.shape}")
print(f"T1 range: {t1_values[t1_quality > 0].min():.0f} - {t1_values[t1_quality > 0].max():.0f} ms")

# ---------------------------------------------------------------------------
# T1 map / quality mask viewer
#
# t1_values and t1_quality are both shape (x, y, z) -- the VFA fit produces a
# single static T1 estimate per voxel from the flip-angle series, so there is
# no time axis here (unlike dce_data, which is x, y, z, t). The widget below
# only exposes a z-slider for that reason; a time slider would have nothing
# to index into.
# ---------------------------------------------------------------------------
import matplotlib.pyplot as plt
from ipywidgets import interact, IntSlider

n_slices = t1_values.shape[-1]


def _show_t1_slice(z):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    t1_slice = t1_values[:, :, z]
    quality_slice = t1_quality[:, :, z]

    im0 = axes[0].imshow(np.where(quality_slice > 0, t1_slice, np.nan), cmap="magma", vmin=0, vmax=3000)
    axes[0].set_title(f"T1 map (masked) — slice {z}")
    axes[0].axis("off")
    fig.colorbar(im0, ax=axes[0], label="T1 (ms)", fraction=0.046)

    im1 = axes[1].imshow(quality_slice, cmap="gray")
    axes[1].set_title(f"Quality mask — slice {z}")
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    plt.tight_layout()
    plt.show()


interact(_show_t1_slice, z=IntSlider(min=0, max=n_slices - 1, step=1, value=n_slices // 2, description="z slice"))