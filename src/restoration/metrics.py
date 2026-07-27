import numpy as np
from skimage.metrics import structural_similarity as ssim

def compute_mse(img1: np.ndarray, img2: np.ndarray) -> float:
    if img1.shape != img2.shape:
        raise ValueError(f'Images must have the same shape to compute MSE. Got {img1.shape} and {img2.shape}')
    diff = img1.astype(np.float64) - img2.astype(np.float64)
    mse = np.mean(diff ** 2)
    return float(mse)

def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = compute_mse(img1, img2)
    if mse == 0:
        return 99.99
    psnr = 10.0 * np.log10(255.0 ** 2 / mse)
    return float(psnr)

def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    if img1.shape != img2.shape:
        raise ValueError(f'Images must have the same shape to compute SSIM. Got {img1.shape} and {img2.shape}')
    if img1.ndim == 3:
        return float(ssim(img1, img2, channel_axis=2, data_range=255.0))
    else:
        return float(ssim(img1, img2, data_range=255.0))