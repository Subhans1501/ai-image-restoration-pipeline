import cv2
import numpy as np

def auto_contrast_stretching(img: np.ndarray, low_percentile: float=1.0, high_percentile: float=99.0) -> np.ndarray:
    if img.ndim == 2:
        img_float = img.astype(np.float32)
        in_min = np.percentile(img_float, low_percentile)
        in_max = np.percentile(img_float, high_percentile)
        if in_max <= in_min:
            return img.copy()
        stretched = (img_float - in_min) * (255.0 / (in_max - in_min))
        return np.clip(stretched, 0, 255).astype(np.uint8)
    else:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        L = lab[:, :, 0].astype(np.float32)
        in_min = np.percentile(L, low_percentile)
        in_max = np.percentile(L, high_percentile)
        if in_max <= in_min:
            return img.copy()
        L_stretched = (L - in_min) * (255.0 / (in_max - in_min))
        lab[:, :, 0] = np.clip(L_stretched, 0, 255).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

def histogram_equalization(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.equalizeHist(img)
    else:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)

def adaptive_histogram_equalization(img: np.ndarray, clip_limit: float=2.0, tile_grid_size: tuple[int, int]=(8, 8)) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    if img.ndim == 2:
        return clahe.apply(img)
    else:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
        ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)