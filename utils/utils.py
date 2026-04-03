import sys

import numpy as np
from tqdm import tqdm

from utils.swt import swt_time_scale_image


def precompute_swt_images(samples, wavelet="db4", J=6, save_path=None):
    """
    samples: numpy array, shape [N, 2, L]
    return: numpy array, shape [N, 1, H, W]
    """
    swt_list = []

    for iq in tqdm(samples, file=sys.stdout, colour='WHITE', ncols=80, desc="Precomputing SWT"):
        img = swt_time_scale_image(iq, wavelet=wavelet, J=J)

        if img.ndim == 2:
            img = img[None, :, :]   # [1, H, W]
        elif img.ndim != 3:
            raise ValueError(f"Unexpected SWT image shape: {img.shape}")

        swt_list.append(img.astype(np.float32))

    swt_np = np.stack(swt_list, axis=0)   # [N, 1, H, W]

    if save_path is not None:
        np.save(save_path, swt_np)

    return swt_np
