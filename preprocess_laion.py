%pip install --no-cache-dir numpy pandas nibabel scipy

import numpy as np
import pandas as pd
import nibabel as nib
from pathlib import Path

DATA_DIR = Path("/home/jovyan/shared/laion-fmri")
SUBJECT = "sub-01"
SESSION = "ses-01"

BETA_DIR = DATA_DIR / "derivatives" / "glmsingle-tedana" / SUBJECT
ROI_DIR = DATA_DIR / "derivatives" / "rois" / SUBJECT / "laion"

OUTPUT_DIR = Path("/home/jovyan/food_selectivity_project/preprocessed_data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Beta directory exists:", BETA_DIR.exists())
print("ROI directory exists:", ROI_DIR.exists())
print("Output directory exists:", OUTPUT_DIR.exists())

mask_path = ROI_DIR / f"{SUBJECT}_space-T1w_res-1pt8_label-laionventral_mask.nii.gz"

mask_img = nib.load(mask_path)
mask = np.asarray(mask_img.dataobj).astype(bool)

print("Mask shape:", mask.shape)
print("Number of ventral voxels:", np.sum(mask))
print("Voxel dimensions:", mask_img.header.get_zooms())

FUNC_DIR = BETA_DIR / SESSION / "func"

beta_path = FUNC_DIR / (
    f"{SUBJECT}_{SESSION}_task-images_space-T1w_"
    "stat-effect_desc-SingletrialBetas_statmap.nii.gz"
)

beta_img = nib.load(beta_path)

print("Beta shape:", beta_img.shape)
print("Beta data type:", beta_img.get_data_dtype())
print("Same spatial dimensions:", beta_img.shape[:3] == mask.shape)
print("Spatial alignment:", np.allclose(beta_img.affine, mask_img.affine))

trials_path = FUNC_DIR / (
    f"{SUBJECT}_{SESSION}_task-images_desc-SingletrialBetas_trials.tsv"
)

trials = pd.read_csv(trials_path, sep="\t")

print("Number of trials:", len(trials))
print("Columns:", trials.columns.tolist())
print(trials.head())

import shutil

with open("/proc/meminfo") as f:
    meminfo = f.read()

print("Memory information:")
for line in meminfo.splitlines():
    if line.startswith(("MemTotal:", "MemAvailable:")):
        print(line)

disk = shutil.disk_usage("/home/jovyan")

print("\nDisk space:")
print(f"Total: {disk.total / 1e9:.2f} GB")
print(f"Used: {disk.used / 1e9:.2f} GB")
print(f"Free: {disk.free / 1e9:.2f} GB")

import gzip
import numpy as np

n_trials = beta_img.shape[3]
n_voxels = int(mask.sum())
volume_shape = beta_img.shape[:3]
volume_size = int(np.prod(volume_shape))

betas = np.empty((n_trials, n_voxels), dtype=np.float32)
mask_flat = mask.ravel(order="F")

with gzip.open(beta_path, "rb") as f:
    f.seek(beta_img.dataobj.offset)

    for i in range(n_trials):
        raw = f.read(volume_size * 4)

        if len(raw) != volume_size * 4:
            raise EOFError(f"Incomplete data at trial {i}")

        volume = np.frombuffer(raw, dtype=beta_img.get_data_dtype())
        betas[i] = volume[mask_flat]

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{n_trials} trials", flush=True)

print("Extracted beta shape:", betas.shape)
print("Contains NaN:", np.isnan(betas).any())
print("Minimum beta:", np.nanmin(betas))
print("Maximum beta:", np.nanmax(betas))

voxel_means = np.mean(betas, axis=0)
voxel_stds = np.std(betas, axis=0)

voxel_stds[voxel_stds == 0] = 1

betas_z = (betas - voxel_means) / voxel_stds

print("Normalized shape:", betas_z.shape)
print("Mean across voxels:", np.mean(betas_z, axis=0)[:5])
print("Std across voxels:", np.std(betas_z, axis=0)[:5])
print("Contains NaN:", np.isnan(betas_z).any())

image_counts = trials["label"].value_counts()

print("Total trials:", len(trials))
print("Unique images:", trials["label"].nunique())
print("Images shown more than once:", (image_counts > 1).sum())

print("\nDistribution of image repetitions:")
print(image_counts.value_counts().sort_index())

print("\nExample repeated images:")
print(image_counts[image_counts > 1].head())

print("Number of beta responses:", betas_z.shape[0])
print("Number of metadata rows:", len(trials))

print("Beta indices sequential:",
      np.array_equal(
          trials["beta_index"].to_numpy(),
          np.arange(betas_z.shape[0])
      ))

print("Session labels:", trials["session"].unique())
print("Number of runs:", trials["run"].nunique())

print(trials.groupby("run").agg(
    n_trials=("beta_index", "size"),
    min_index=("beta_index", "min"),
    max_index=("beta_index", "max")
))

print("\nFirst 15 trials:")
print(trials[["run", "beta_index", "label"]].head(15))

print("\nLast 5 trials:")
print(trials[["run", "beta_index", "label"]].tail())

expected_indices = np.arange(len(trials))

actual_indices = (
    (trials["run"].to_numpy() - 1) * 87
    + trials["beta_index"].to_numpy()
)

print("Trial ordering matches:", np.array_equal(actual_indices, expected_indices))
print("Total trials:", len(trials))
print("Total beta volumes:", betas_z.shape[0])
print("Unique global indices:", len(np.unique(actual_indices)))

import gzip

def preprocess_session(session_number):
    session = f"ses-{session_number:02d}"
    func_dir = BETA_DIR / session / "func"

    beta_file = func_dir / (
        f"{SUBJECT}_{session}_task-images_space-T1w_"
        "stat-effect_desc-SingletrialBetas_statmap.nii.gz"
    )

    trials_file = func_dir / (
        f"{SUBJECT}_{session}_task-images_desc-SingletrialBetas_trials.tsv"
    )

    img = nib.load(beta_file)
    metadata = pd.read_csv(trials_file, sep="\t")

    n_trials = img.shape[3]
    volume_size = int(np.prod(img.shape[:3]))
    mask_flat = mask.ravel(order="F")

    if img.shape[:3] != mask.shape:
        raise ValueError(f"Shape mismatch in {session}")

    if not np.allclose(img.affine, mask_img.affine):
        raise ValueError(f"Spatial alignment mismatch in {session}")

    if len(metadata) != n_trials:
        raise ValueError(f"Trial count mismatch in {session}")

    responses = np.empty((n_trials, int(mask.sum())), dtype=np.float32)

    with gzip.open(beta_file, "rb") as f:
        f.seek(img.dataobj.offset)

        for i in range(n_trials):
            raw = f.read(volume_size * 4)

            if len(raw) != volume_size * 4:
                raise EOFError(f"Incomplete data in {session}, trial {i}")

            volume = np.frombuffer(raw, dtype=img.get_data_dtype())
            responses[i] = volume[mask_flat]

    means = responses.mean(axis=0)
    stds = responses.std(axis=0)
    stds[stds == 0] = 1

    responses = (responses - means) / stds

    print(f"{session} complete: {responses.shape}", flush=True)

    return responses, metadata

betas_z_ses02, trials_ses02 = preprocess_session(2)

print("Normalized response shape:", betas_z_ses02.shape)
print("Number of image labels:", len(trials_ses02))
print("Contains NaN:", np.isnan(betas_z_ses02).any())

all_betas = [betas_z, betas_z_ses02]
all_trials = [trials, trials_ses02]

for session_number in range(3, 31):
    session_betas, session_trials = preprocess_session(session_number)

    all_betas.append(session_betas)
    all_trials.append(session_trials)

print("\nAll sessions processed!")
print("Sessions:", len(all_betas))
print("Total trials:", sum(len(x) for x in all_betas))

all_betas_combined = np.concatenate(all_betas, axis=0)
all_trials_combined = pd.concat(all_trials, ignore_index=True)

print("Combined beta shape:", all_betas_combined.shape)
print("Total trials:", len(all_trials_combined))
print("Unique images:", all_trials_combined["label"].nunique())
print("Contains NaN:", np.isnan(all_betas_combined).any())

image_labels = all_trials_combined["label"].to_numpy()

unique_images, inverse_indices, repetition_counts = np.unique(
    image_labels,
    return_inverse=True,
    return_counts=True
)

averaged_betas = np.zeros(
    (len(unique_images), all_betas_combined.shape[1]),
    dtype=np.float32
)

np.add.at(averaged_betas, inverse_indices, all_betas_combined)
averaged_betas /= repetition_counts[:, None]

print("Original shape:", all_betas_combined.shape)
print("Averaged shape:", averaged_betas.shape)
print("Unique images:", len(unique_images))
print("Maximum repetitions:", repetition_counts.max())
print("Contains NaN:", np.isnan(averaged_betas).any())

voxel_minimums = np.min(averaged_betas, axis=0)

nmf_input = averaged_betas - voxel_minimums

print("NMF input shape:", nmf_input.shape)
print("Minimum value:", np.min(nmf_input))
print("Maximum value:", np.max(nmf_input))
print("All values nonnegative:", np.all(nmf_input >= 0))
print("Contains NaN:", np.isnan(nmf_input).any())

import os
import shutil
import subprocess

for location in ["/home/jovyan", "/tmp", str(OUTPUT_DIR)]:
    usage = shutil.disk_usage(location)
    print(f"{location}: {usage.free / 1e9:.2f} GB free")

print("\nOutput directory:", OUTPUT_DIR)
print("NMF data still in memory:", nmf_input.shape)
print("NMF data size:", round(nmf_input.nbytes / 1e6, 2), "MB")

print("\nStorage quota information:")
subprocess.run(["bash", "-c", "quota -s 2>&1 || true"])

from pathlib import Path
import numpy as np

TEMP_DIR = Path("/tmp/food_selectivity_project")
TEMP_DIR.mkdir(parents=True, exist_ok=True)

np.save(TEMP_DIR / "sub-01_nmf_input.npy", nmf_input)
np.save(TEMP_DIR / "sub-01_image_labels.npy", unique_images)

print("NMF matrix saved:", (TEMP_DIR / "sub-01_nmf_input.npy").exists())
print("Image labels saved:", (TEMP_DIR / "sub-01_image_labels.npy").exists())
print("Saved to:", TEMP_DIR)

from pathlib import Path
import numpy as np

share_path = Path("/tmp/food_selectivity_project/sub-01_nmf_dataset.npz")

np.savez_compressed(
    share_path,
    nmf_input=nmf_input,
    image_labels=unique_images
)

print("File saved:", share_path)
print("File size (MB):", round(share_path.stat().st_size / 1e6, 2))

from IPython.display import display, HTML
from pathlib import Path
from urllib.parse import quote

file_path = Path("/tmp/food_selectivity_project/sub-01_nmf_dataset.npz")

download_url = "/files/" + quote(str(file_path).lstrip("/"))

display(HTML(
    f'<a href="{download_url}" download="sub-01_nmf_dataset.npz">'
    'Download NMF Dataset</a>'
))
