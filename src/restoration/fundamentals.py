import cv2
import numpy as np
import os

def load_image(path: str, flag: int=cv2.IMREAD_COLOR) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f'Image not found at path: {path}')
    img = cv2.imread(path, flag)
    if img is None:
        raise ValueError(f'Failed to decode image from path: {path}')
    if flag == cv2.IMREAD_COLOR:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def save_image(img: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if img.ndim == 3:
        save_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        save_img = img
    cv2.imwrite(path, save_img)

def to_grayscale(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.copy()
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError('Image must be an RGB (3-channel) image.')
    img_float = img.astype(np.float32)
    gray = 0.299 * img_float[:, :, 0] + 0.587 * img_float[:, :, 1] + 0.114 * img_float[:, :, 2]
    return np.clip(gray, 0, 255).astype(np.uint8)

def normalize_image(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return img.astype(np.float32)

def denormalize_image(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.copy()
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)

def resize_keep_aspect(img: np.ndarray, max_dim: int=800) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img.copy()
    scale = max_dim / float(max(h, w))
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)