import cv2
import numpy as np
from .fundamentals import to_grayscale

def estimate_blur(img: np.ndarray) -> float:
    gray = to_grayscale(img)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())

def add_gaussian_blur(img: np.ndarray, kernel_size: int=5, sigma: float=1.5) -> np.ndarray:
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)

def add_motion_blur(img: np.ndarray, size: int=15, angle: float=45.0) -> np.ndarray:
    if size <= 0:
        return img.copy()
    kernel = np.zeros((size, size), dtype=np.float32)
    center = (size - 1) // 2
    kernel[center, :] = 1.0
    M = cv2.getRotationMatrix2D((center, center), angle, 1.0)
    kernel = cv2.warpAffine(kernel, M, (size, size))
    kernel_sum = np.sum(kernel)
    if kernel_sum > 0:
        kernel /= kernel_sum
    else:
        kernel[center, :] = 1.0 / size
    return cv2.filter2D(img, -1, kernel)