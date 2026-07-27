import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any
from src.restoration import load_image, save_image, RestorationPipeline

INPUT_DIR = 'data'
OUTPUT_DIR = 'data/output'

def setup_directories():
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_comparison_dashboard(degraded: np.ndarray, restored: np.ndarray, report: Dict[str, Any], filename: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(degraded)
    init_diag = report['initial_diagnostics']
    axes[0].set_title(f'Degraded Image ({filename})', fontsize=14, fontweight='bold', color='#FF6B6B')
    deg_text = f"Est. Noise Sigma: {init_diag['noise_level']:.2f}\nImpulse Ratio: {init_diag['impulse_ratio'] * 100:.2f}%\nBlur Score: {init_diag['blur_score']:.1f}\nContrast StdDev: {init_diag['contrast_std']:.1f}\nDynamic Range: {init_diag['dynamic_range']}"
    axes[0].text(10, degraded.shape[0] - 15, deg_text, color='white', weight='bold', bbox=dict(facecolor='black', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.5'), fontsize=10)
    axes[0].axis('off')
    axes[1].imshow(restored)
    post_diag = report['post_diagnostics']
    axes[1].set_title('Restored Image (AI Pipeline)', fontsize=14, fontweight='bold', color='#4D96FF')
    steps_applied = '\n'.join(report['applied_steps']) if report['applied_steps'] else 'No steps applied'
    rest_text = f'Restoration Stages:\n{steps_applied}\n\n'
    rest_text += f"Final Noise Sigma: {post_diag['noise_level']:.2f}\nFinal Blur Score: {post_diag['blur_score']:.1f}"
    axes[1].text(10, restored.shape[0] - 15, rest_text, color='white', weight='bold', bbox=dict(facecolor='black', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.5'), fontsize=10)
    axes[1].axis('off')
    plt.tight_layout()
    dashboard_path = os.path.join(OUTPUT_DIR, f'dashboard_{filename}')
    plt.savefig(dashboard_path, dpi=150, bbox_inches='tight')
    plt.close()

def main():
    print('=' * 60)
    print('   AI-POWERED IMAGE RESTORATION PIPELINE (CLI BATCH RUNNER)')
    print('=' * 60)
    setup_directories()
    pipeline = RestorationPipeline()
    all_files = [f for f in os.listdir(INPUT_DIR) if os.path.isfile(os.path.join(INPUT_DIR, f)) and f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    all_files = sorted(all_files)
    print(f'\n[*] Found {len(all_files)} images to restore. Commencing processing...\n')
    markdown_report = []
    markdown_report.append('# AI Image Restoration Batch Report\n')
    markdown_report.append('This report lists the automatically diagnosed quality metrics and the corresponding restoration stages applied to your historical photo dataset.\n')
    markdown_report.append('### 📊 Metrics Guide')
    markdown_report.append('- **Estimated Noise (Sigma)**: Represents high-frequency noise (like film grain or scanner dust). A bilateral or median denoising filter is triggered for values above `3.0` to smooth out noise while preserving edges.')
    markdown_report.append('- **Sharpness Score (Laplacian Var)**: Measures the quantity of distinct edges. A value below `120` indicates blur, automatically triggering an unsharp mask filter to restore details (unless noise is extremely high).')
    markdown_report.append('\n---\n')
    markdown_report.append('### 📈 Batch Restoration Results\n')
    markdown_report.append('| Image Name | Noise (Before) | Noise (After) | Sharpness (Before) | Sharpness (After) | Applied Restoration Stages |')
    markdown_report.append('| :--- | :---: | :---: | :---: | :---: | :--- |')
    for filename in all_files:
        img_path = os.path.join(INPUT_DIR, filename)
        print(f'[*] Processing {filename}...')
        img = load_image(img_path)
        restored, report = pipeline.restore(img)
        save_image(restored, os.path.join(OUTPUT_DIR, f'restored_{filename}'))
        save_comparison_dashboard(img, restored, report, filename)
        init_diag = report['initial_diagnostics']
        post_diag = report['post_diagnostics']
        steps_applied = ', '.join(report['applied_steps']) if report['applied_steps'] else 'None (Optimal Quality)'
        print(f"    - Diagnosed: Noise = {init_diag['noise_level']:.2f}, Sharpness = {init_diag['blur_score']:.1f}")
        print(f'    - Applied Stages: {steps_applied}')
        print(f'    - Saved restored image & comparison dashboard.\n')
        markdown_report.append(f"| **{filename}** | {init_diag['noise_level']:.2f} | {post_diag['noise_level']:.2f} | {int(init_diag['blur_score'])} | {int(post_diag['blur_score'])} | {steps_applied} |")
    report_path = os.path.join(OUTPUT_DIR, 'restoration_summary.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(markdown_report))
    print('=' * 60)
    print(f'[*] Processing completed! Outputs saved to {OUTPUT_DIR}/')
    print(f'[*] Markdown summary report written to {report_path}')
    print('=' * 60)

if __name__ == '__main__':
    main()