## This script performs histogram equalization on AHEAD scans (t1corr_intensity_corrected)
#  and creates a new folder with the saved images

import os
import nibabel as nib
import numpy as np
from skimage import exposure

input_dir = "/net/beegfs/groups/iqbrain/P104965/data_linda/t1/masked_intensitycorrection"
output_dir = "/net/beegfs/groups/iqbrain/P104965/data_linda/t1/masked_intensitycorrection_eqbrain"

os.makedirs(output_dir, exist_ok=True) 

for filename in os.listdir(input_dir):

    input_path = os.path.join(input_dir, filename)
    output_filename = filename.replace(".nii.gz", "_eqbrain.nii.gz")
    output_path = os.path.join(output_dir, output_filename)

    img = nib.load(input_path)
    data = img.get_fdata()

    data[data < 0] = 0  # set negative values to zero
    mask = data > 0
    # Equalize on brain voxels only: 
    equalized = exposure.equalize_hist(data, mask=mask)
    equalized[~mask] = 0

    new_img = nib.Nifti1Image(
        equalized.astype(np.float32),
        img.affine,
        img.header.copy()
    )

    nib.save(new_img, output_path)

    print(f"Saved: {output_filename}")
