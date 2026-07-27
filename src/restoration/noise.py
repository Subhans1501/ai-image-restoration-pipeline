import cv2
import numpy as np
from .fundamentals import to_grayscale

def estimate_noise(img: np.ndarray) -> float:
    gray = to_grayscale(img)
    K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    res = cv2.filter2D(gray.astype(np.float32), -1, K, borderType=cv2.BORDER_CONSTANT)
    res_interior = res[1:-1, 1:-1]
    sum_abs = np.sum(np.abs(res_interior))
    num_pixels = res_interior.size
    if num_pixels == 0:
        return 0.0
    sigma = sum_abs * np.sqrt(np.pi / 2.0) / (6.0 * num_pixels)
    return float(sigma)

def detect_impulse_noise_ratio(img: np.ndarray, sat_threshold: int=5, diff_threshold: int=25) -> float:
    gray = to_grayscale(img)
    med = cv2.medianBlur(gray, 3)
    diff = cv2.absdiff(gray, med)
    is_saturated = (gray <= sat_threshold) | (gray >= 255 - sat_threshold)
    is_outlier = diff > diff_threshold
    impulse_pixels = is_saturated & is_outlier
    ratio = float(np.mean(impulse_pixels))
    return ratio

def add_gaussian_noise(img: np.ndarray, mean: float=0.0, sigma: float=15.0) -> np.ndarray:
    noise = np.random.normal(mean, sigma, img.shape).astype(np.float32)
    noisy_img = img.astype(np.float32) + noise
    return np.clip(noisy_img, 0, 255).astype(np.uint8)

def add_salt_and_pepper_noise(img: np.ndarray, density: float=0.05) -> np.ndarray:
    noisy_img = img.copy()
    h, w = img.shape[:2]
    prob = np.random.rand(h, w)
    salt_mask = prob < density / 2.0
    pepper_mask = (prob >= density / 2.0) & (prob < density)
    if img.ndim == 3:
        for c in range(3):
            noisy_img[salt_mask, c] = 255
            noisy_img[pepper_mask, c] = 0
    else:
        noisy_img[salt_mask] = 255
        noisy_img[pepper_mask] = 0
    return noisy_img