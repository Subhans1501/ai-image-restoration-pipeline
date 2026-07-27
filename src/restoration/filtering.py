import cv2
import numpy as np

def create_gaussian_kernel(kernel_size: int, sigma: float) -> np.ndarray:
    if kernel_size % 2 == 0:
        kernel_size += 1
    ax = np.linspace(-(kernel_size - 1) / 2.0, (kernel_size - 1) / 2.0, kernel_size)
    gauss = np.exp(-0.5 * np.square(ax) / np.square(sigma))
    kernel = np.outer(gauss, gauss)
    return kernel / np.sum(kernel)

def custom_convolve2d(img_2d: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    k_h, k_w = kernel.shape
    pad_h = k_h // 2
    pad_w = k_w // 2
    img_padded = np.pad(img_2d, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')
    windows = np.lib.stride_tricks.sliding_window_view(img_padded, (k_h, k_w))
    res = np.sum(windows * kernel, axis=(-2, -1))
    return np.clip(res, 0, 255)

def custom_gaussian_filter(img: np.ndarray, kernel_size: int=5, sigma: float=1.5) -> np.ndarray:
    kernel = create_gaussian_kernel(kernel_size, sigma)
    if img.ndim == 3:
        out = np.zeros_like(img, dtype=np.float32)
        for c in range(3):
            out[:, :, c] = custom_convolve2d(img[:, :, c].astype(np.float32), kernel)
        return out.astype(np.uint8)
    else:
        return custom_convolve2d(img.astype(np.float32), kernel).astype(np.uint8)

def custom_median_filter(img: np.ndarray, kernel_size: int=3) -> np.ndarray:
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    if img.ndim == 3:
        out = np.zeros_like(img)
        for c in range(3):
            img_c = img[:, :, c]
            img_padded = np.pad(img_c, pad, mode='reflect')
            windows = np.lib.stride_tricks.sliding_window_view(img_padded, (kernel_size, kernel_size))
            h_out, w_out = windows.shape[:2]
            flat_windows = windows.reshape(h_out, w_out, -1)
            out[:, :, c] = np.median(flat_windows, axis=-1)
        return out.astype(np.uint8)
    else:
        img_padded = np.pad(img, pad, mode='reflect')
        windows = np.lib.stride_tricks.sliding_window_view(img_padded, (kernel_size, kernel_size))
        h_out, w_out = windows.shape[:2]
        flat_windows = windows.reshape(h_out, w_out, -1)
        return np.median(flat_windows, axis=-1).astype(np.uint8)

def opencv_gaussian_filter(img: np.ndarray, kernel_size: int=5, sigma: float=1.5) -> np.ndarray:
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)

def opencv_median_filter(img: np.ndarray, kernel_size: int=3) -> np.ndarray:
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.medianBlur(img, kernel_size)

def bilateral_filter(img: np.ndarray, d: int=9, sigma_color: float=75.0, sigma_space: float=75.0) -> np.ndarray:
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)

def unsharp_masking(img: np.ndarray, blur_sigma: float=1.5, strength: float=1.5) -> np.ndarray:
    img_float = img.astype(np.float32)
    blurred = cv2.GaussianBlur(img_float, (0, 0), blur_sigma)
    sharp = img_float + strength * (img_float - blurred)
    return np.clip(sharp, 0, 255).astype(np.uint8)

def laplacian_sharpening(img: np.ndarray, strength: float=0.5) -> np.ndarray:
    kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)
    img_float = img.astype(np.float32)
    details = cv2.filter2D(img_float, -1, kernel)
    sharp = img_float + strength * details
    return np.clip(sharp, 0, 255).astype(np.uint8)