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



vfa_series = [s for s in series if s.role_hint=="vfa"]
vfa_data = load_dicom_series(vfa_series)

# Load DCE-MRI data (returns PerfusionDataset)
dce_series = next(s for s in series if s.role_hint == "dynamic")
dce_data = load_dicom_series(dce_series, modality=Modality.DCE)



# Define acquisition parameters
flip_angles = np.array([5, 10, 15, 20, 25, 30])  # degrees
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
vfa_data.acquisition_params = DCEAcquisitionParams(
    tr=tr, flip_angles=flip_angles
)

# Compute T1 map using Variable Flip Angle method
t1_result = osipy.compute_t1_map(vfa_data, method="vfa")

# The result is a T1MappingResult with t1_map (ParameterMap) and quality_mask
t1_values = t1_result.t1_map.values
t1_quality = t1_result.quality_mask

print(f"T1 map shape: {t1_values.shape}")
print(f"T1 range: {t1_values[t1_quality > 0].min():.0f} - {t1_values[t1_quality > 0].max():.0f} ms")