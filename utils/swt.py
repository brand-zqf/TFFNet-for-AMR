import numpy as np
import pywt


def swt_time_scale_image(iq, wavelet="db4", J=6):
    I = iq[0]
    Q = iq[1]

    mag = np.sqrt(I**2 + Q**2)

    coeffs = pywt.swt(mag, wavelet, level=J)
    img = np.stack([c[1] for c in coeffs], axis=0)  # [J, L]

    return img.astype(np.float32)
