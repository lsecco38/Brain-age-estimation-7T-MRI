## This script performs histogram equalization on AHEAD scans (t1corr_intensity_corrected)
#  and creates a new folder with the saved images

import os
import nibabel as nib
import numpy as np
from skimage import exposure

input_dir = "/net/beegfs/groups/iqbrain/P104965/data_linda/t1/masked_intensitycorrection"
output_dir = "/net/beegfs/groups/iqbrain/P104965/data_linda/t1/masked_intensitycorrection_matchbrain"

reference_path = "/net/beegfs/groups/iqbrain/P104965/data_linda/IXI_skull-stripped_test/IXI025-Guys-0852-T1.nii.gz"
ref_img = nib.load(reference_path)
ref_data = ref_img.get_fdata(dtype=np.float32)
# set background to zero and save positive values
ref_data[ref_data < 0] = 0
ref_mask = ref_data > 0
ixi_values = ref_data[ref_mask]

os.makedirs(output_dir, exist_ok=True) 

for filename in os.listdir(input_dir):

    input_path = os.path.join(input_dir, filename)
    output_filename = filename.replace(".nii.gz", "_matchbrain.nii.gz")
    output_path = os.path.join(output_dir, output_filename)

    img = nib.load(input_path)
    data = img.get_fdata()

    data[data < 0] = 0  # set negative values to zero
    mask = data > 0

    matched = np.zeros(data.shape, dtype=np.float32)

    matched_values = exposure.match_histograms(
        data[mask],
        ixi_values,
        channel_axis=None
    )

    matched[mask] = matched_values.astype(np.float32)

    new_img = nib.Nifti1Image(
        matched,
        img.affine,
        img.header.copy()
    )

    nib.save(new_img, output_path)

    print(f"Saved: {output_filename}")


