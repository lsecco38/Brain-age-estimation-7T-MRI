## Unified inference pipeline

The original BrainAge inference pipeline was extended to support 
multiple pre-trained models and different preprocessing configurations 
within a single inference script (`run_inference_unified.py`).

The main modifications include:

- Integration of the pre-trained weights and architecture of the 
  sagittal T1 model.
- Implementation of model-specific inference pipelines for volumetric T1, 
  sagittal T1 and T2 models.
- Decoupling skull stripping from N4 bias-field correction and 
  affine registration, allowing greater flexibility in image preprocessing.
- Introduction of configurable preprocessing options according to 
  model-specific input requirements and the preprocessing already 
  applied to the input images.

In particular, this implementation supports images that have already 
been skull-stripped but still require spatial registration and 
bias-field correction, without applying HD-BET again.

The modified preprocessing pipeline is implemented in 
`pre_process_volT1.py`.

## Requirements

All dependencies required to run the modified inference pipeline 
are managed through the dedicated Conda environment (`brainage_gpu`).

Activate the environment before running inference:

```bash
conda activate brainage_gpu
```

Input MRI scans must be provided in NIfTI format (`.nii` or `.nii.gz`).

## Supported models

| Model | Argument | Expected input |
|---|---|---|
| Volumetric T1 (Wood et al., 2022) | `t1` | Skull-stripped and registered T1-weighted MRI |
| Sagittal T1 (Wood et al., 2024) | `sag_T1` | Minimally preprocessed full-head sagittal T1-weighted MRI |
| Axial T2 (Wood et al., 2022) | `t2` | Full-head or skull-stripped T2-weighted MRI, depending on the selected model |

## Usage

Inference requires a CSV file containing the following columns:

- `ID`: unique subject or scan identifier.
- `file_name`: path to the corresponding NIfTI file.
- `Age` (optional): chronological age in years, required for 
  performance evaluation.

The general syntax is:

```bash
python run_inference_unified.py \
    --project_name PROJECT_NAME \
    --csv_file PATH_TO_CSV \
    --sequence MODEL \
    [optional arguments]
```

### Command-line arguments

| Argument | Description |
|---|---|
| `--project_name` | Unique name of the inference experiment. |
| `--csv_file` | Path to the input CSV file. |
| `--sequence` | Model selection: `t1`, `sag_T1` or `t2` (default: `t2`). |
| `--gpu` | Enables GPU-based inference. |
| `--return_metrics` | Calculates MAE and Pearson's correlation coefficient and generates a scatter plot. Requires the `Age` column. |
| `--skull_strip` | Enables skull stripping using HD-BET. For volumetric T1, N4 correction and affine registration are also applied. |
| `--skip_skull_strip` | Skips HD-BET while retaining N4 correction and affine registration for volumetric T1 images. |
| `--ensemble` | Loads the available volumetric T1 checkpoints and averages their predictions. |

## Preprocessing configurations

For the volumetric T1 model, three preprocessing configurations 
are available:

| Option | Skull stripping | N4 bias correction | Affine registration |
|---|---|---|---|
| `--skull_strip` | Yes | Yes | Yes |
| `--skip_skull_strip` | No | Yes | Yes |
| Neither flag | No | No | No |

The third configuration is intended for images that have already 
undergone the required advanced preprocessing.

Regardless of the selected configuration, the common inference 
pipeline includes:

- Voxel reorientation.
- Resampling to 1.4 mm isotropic resolution.
- Cropping and padding to 130 × 130 × 130 voxels.
- Global Z-score intensity normalisation.
- Intensity clipping to the range [-1, 5].

## Inference examples

### Volumetric T1 – full preprocessing

```bash
python run_inference_unified.py \
    --project_name volumetric_full \
    --csv_file data.csv \
    --sequence t1 \
    --skull_strip \
    --gpu \
    --return_metrics
```

### Volumetric T1 – already skull-stripped images

```bash
python run_inference_unified.py \
    --project_name volumetric_registration \
    --csv_file data.csv \
    --sequence t1 \
    --skip_skull_strip \
    --gpu \
    --return_metrics
```

### Volumetric T1 – externally preprocessed images

```bash
python run_inference_unified.py \
    --project_name volumetric_preprocessed \
    --csv_file data.csv \
    --sequence t1 \
    --gpu \
    --return_metrics
```

### Sagittal T1

```bash
python run_inference_unified.py \
    --project_name sagittal_T1 \
    --csv_file data.csv \
    --sequence sag_T1 \
    --gpu \
    --return_metrics
```

### Volumetric T1 – ensemble inference

The volumetric T1 model uses the seed 60 checkpoint by default. 
The `--ensemble` argument enables inference using all available 
checkpoints in the corresponding model directory.

## Outputs

The inference script generates a CSV file containing the predicted 
brain age for each successfully processed subject.

When `--return_metrics` is enabled, the script additionally 
returns chronological ages, computes prediction performance 
(MAE and Pearson's correlation coefficient), and generates a 
predicted-versus-chronological-age scatter plot.
