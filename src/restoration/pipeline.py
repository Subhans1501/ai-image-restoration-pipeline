import numpy as np
import cv2
from typing import Dict, Any, Tuple, List
from .fundamentals import to_grayscale
from .noise import estimate_noise, detect_impulse_noise_ratio
from .blur import estimate_blur
from .filtering import opencv_median_filter, bilateral_filter, unsharp_masking
from .enhancement import auto_contrast_stretching, adaptive_histogram_equalization

class RestorationPipeline:

    def __init__(self, noise_threshold: float=3.0, impulse_threshold: float=0.005, blur_threshold: float=120.0, contrast_std_threshold: float=20.0):
        self.noise_threshold = noise_threshold
        self.impulse_threshold = impulse_threshold
        self.blur_threshold = blur_threshold
        self.contrast_std_threshold = contrast_std_threshold

    def analyze_image(self, img: np.ndarray) -> Dict[str, Any]:
        gray = to_grayscale(img)
        noise_lvl = estimate_noise(img)
        impulse_rat = detect_impulse_noise_ratio(img)
        blur_val = estimate_blur(img)
        if img.ndim == 3:
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            l_channel = lab[:, :, 0]
        else:
            l_channel = gray
        std_dev = float(np.std(l_channel))
        dyn_range = int(np.max(l_channel) - np.min(l_channel))
        mean_val = float(np.mean(l_channel))
        needs_denoise_median = impulse_rat > self.impulse_threshold
        needs_denoise_gaussian = noise_lvl > self.noise_threshold
        needs_sharpen = blur_val < self.blur_threshold and noise_lvl < 10.0
        needs_contrast_boost = std_dev < self.contrast_std_threshold or dyn_range < 160
        return {'noise_level': noise_lvl, 'impulse_ratio': impulse_rat, 'blur_score': blur_val, 'contrast_std': std_dev, 'dynamic_range': dyn_range, 'brightness_mean': mean_val, 'recommendations': {'median_filter': needs_denoise_median, 'gaussian_bilateral_filter': needs_denoise_gaussian, 'sharpening': needs_sharpen, 'contrast_stretching': needs_contrast_boost}}

    def restore(self, img: np.ndarray, manual_config: Dict[str, Any]=None) -> Tuple[np.ndarray, Dict[str, Any]]:
        diagnostics = self.analyze_image(img)
        recs = diagnostics['recommendations']
        work_img = img.copy()
        applied_steps = []
        apply_median = recs['median_filter']
        median_kernel = 3
        if manual_config and 'force_median' in manual_config:
            if manual_config['force_median'] is not None:
                apply_median = manual_config['force_median']
                median_kernel = manual_config.get('median_kernel', 3)
        if apply_median:
            work_img = opencv_median_filter(work_img, kernel_size=median_kernel)
            applied_steps.append(f'Median Filter (size {median_kernel})')
        apply_bilateral = recs['gaussian_bilateral_filter']
        bil_d = 9
        bil_color = 50.0
        bil_space = 50.0
        if manual_config and 'force_bilateral' in manual_config:
            if manual_config['force_bilateral'] is not None:
                apply_bilateral = manual_config['force_bilateral']
                bil_d = manual_config.get('bilateral_d', 9)
                bil_color = manual_config.get('bilateral_sigma_color', 50.0)
                bil_space = manual_config.get('bilateral_sigma_space', 50.0)
        if apply_bilateral:
            work_img = bilateral_filter(work_img, d=bil_d, sigma_color=bil_color, sigma_space=bil_space)
            applied_steps.append(f'Bilateral Denoising (d={bil_d}, sc={bil_color:.1f}, ss={bil_space:.1f})')
        apply_contrast = recs['contrast_stretching']
        contrast_method = 'clahe' if recs['contrast_stretching'] else 'none'
        if manual_config and 'force_contrast' in manual_config:
            if manual_config['force_contrast'] is not None:
                apply_contrast = manual_config['force_contrast']
                contrast_method = manual_config.get('contrast_method', 'clahe')
        if apply_contrast and contrast_method != 'none':
            if contrast_method == 'auto_stretch':
                work_img = auto_contrast_stretching(work_img)
                applied_steps.append('Auto Contrast Stretching')
            elif contrast_method == 'clahe':
                work_img = adaptive_histogram_equalization(work_img, clip_limit=2.0)
                applied_steps.append('Adaptive Histogram Equalization (CLAHE)')
            elif contrast_method == 'global_equalize':
                from .enhancement import histogram_equalization
                work_img = histogram_equalization(work_img)
                applied_steps.append('Global Histogram Equalization')
        apply_sharpen = recs['sharpening']
        sharpen_strength = 1.0
        sharpen_sigma = 1.0
        if manual_config and 'force_sharpen' in manual_config:
            if manual_config['force_sharpen'] is not None:
                apply_sharpen = manual_config['force_sharpen']
                sharpen_strength = manual_config.get('sharpen_strength', 1.0)
                sharpen_sigma = manual_config.get('sharpen_blur_sigma', 1.0)
        if apply_sharpen:
            work_img = unsharp_masking(work_img, blur_sigma=sharpen_sigma, strength=sharpen_strength)
            applied_steps.append(f'Unsharp Masking Sharpen (strength={sharpen_strength:.1f})')
        post_diagnostics = self.analyze_image(work_img)
        pipeline_report = {'initial_diagnostics': diagnostics, 'post_diagnostics': post_diagnostics, 'applied_steps': applied_steps, 'auto_pipeline_triggered': manual_config is None}
        return (work_img, pipeline_report)