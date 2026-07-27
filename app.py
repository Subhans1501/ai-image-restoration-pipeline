import streamlit as st
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from PIL import Image
import io
from src.restoration import load_image, save_image, RestorationPipeline, compute_mse, compute_psnr, compute_ssim, add_gaussian_noise, add_salt_and_pepper_noise, add_gaussian_blur, add_motion_blur, to_grayscale
st.set_page_config(page_title='AI-Powered Image Restoration Workbench', layout='wide', initial_sidebar_state='expanded')
st.markdown("\n<style>\n    /* Dark Theme Core Adjustments */\n    .stApp {\n        background: linear-gradient(135deg, #0f0f17 0%, #1c1a2e 100%);\n        color: #e2e8f0;\n    }\n    \n    /* Headers & Title Styling */\n    h1, h2, h3 {\n        font-family: 'Outfit', 'Inter', sans-serif;\n        font-weight: 700;\n        letter-spacing: -0.5px;\n    }\n    .main-title {\n        background: linear-gradient(90deg, #4d96ff, #6bcbf5, #8a88f8);\n        -webkit-background-clip: text;\n        -webkit-text-fill-color: transparent;\n        font-size: 2.8rem;\n        font-weight: 800;\n        margin-bottom: 0.2rem;\n        text-shadow: 0px 4px 12px rgba(77, 150, 255, 0.15);\n    }\n    .sub-title {\n        color: #94a3b8;\n        font-size: 1.1rem;\n        margin-bottom: 2rem;\n    }\n    \n    /* Neon Glowing Cards */\n    .card {\n        background: rgba(30, 27, 57, 0.65);\n        backdrop-filter: blur(12px);\n        border: 1px solid rgba(255, 255, 255, 0.08);\n        border-radius: 16px;\n        padding: 1.5rem;\n        margin-bottom: 1.5rem;\n        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);\n    }\n    \n    .card-neon-blue {\n        border-left: 5px solid #4d96ff;\n    }\n    .card-neon-green {\n        border-left: 5px solid #00e676;\n    }\n    .card-neon-purple {\n        border-left: 5px solid #9d4edd;\n    }\n    \n    /* Metrics Board styling */\n    .metric-value {\n        font-size: 2rem;\n        font-weight: 800;\n        color: #ffffff;\n        margin-bottom: 0.1rem;\n    }\n    .metric-label {\n        font-size: 0.85rem;\n        color: #94a3b8;\n        text-transform: uppercase;\n        letter-spacing: 1px;\n    }\n    .metric-delta-pos {\n        color: #00e676;\n        font-weight: 600;\n        font-size: 0.9rem;\n    }\n    .metric-delta-neg {\n        color: #ff6b6b;\n        font-weight: 600;\n        font-size: 0.9rem;\n    }\n</style>\n", unsafe_allow_html=True)
INPUT_DIR = 'data'

def get_pil_image_download_bytes(img_array: np.ndarray, format='JPEG') -> bytes:
    pil_img = Image.fromarray(img_array)
    buf = io.BytesIO()
    pil_img.save(buf, format=format)
    return buf.getvalue()

def render_matplotlib_hist(orig_img: np.ndarray, rest_img: np.ndarray):
    orig_gray = to_grayscale(orig_img)
    rest_gray = to_grayscale(rest_img)
    fig, ax = plt.subplots(figsize=(6, 2.5), facecolor='none')
    ax.set_facecolor('none')
    hist_orig, bins = np.histogram(orig_gray, bins=256, range=[0, 256])
    hist_rest, _ = np.histogram(rest_gray, bins=256, range=[0, 256])
    ax.plot(hist_orig, color='#ff6b6b', label='Degraded', alpha=0.8, linewidth=1.5)
    ax.plot(hist_rest, color='#4d96ff', label='Restored', alpha=0.8, linewidth=1.5)
    ax.set_title('Luminance Histogram Comparison', color='white', fontsize=10, weight='bold')
    ax.legend(facecolor='#1e1b39', edgecolor='none', labelcolor='white', fontsize=8)
    ax.tick_params(colors='white', labelsize=8)
    ax.spines['bottom'].set_color('#475569')
    ax.spines['left'].set_color('#475569')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, color='#334155', alpha=0.3, linestyle='--')
    plt.tight_layout()
    return fig
st.markdown("<div class='main-title'>AI-Powered Image Restoration</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Restore scanned historical archives and degraded photographs automatically using state-of-the-art diagnostic filters.</div>", unsafe_allow_html=True)
st.sidebar.markdown('### 🖼️ Image Selection')
sample_files = []
if os.path.exists(INPUT_DIR):
    sample_files = [f for f in os.listdir(INPUT_DIR) if os.path.isfile(os.path.join(INPUT_DIR, f)) and f.lower().endswith(('.jpg', '.jpeg', '.png')) and (not f.startswith('synthetic_')) and (not f.startswith('restored_'))]
sample_files = sorted(sample_files)
image_sources = ['Upload Custom Image'] + [f'Sample: {f}' for f in sample_files]
image_choice = st.sidebar.selectbox('Choose Image Source', image_sources)
base_image = None
image_name = 'custom'
if image_choice == 'Upload Custom Image':
    uploaded_file = st.sidebar.file_uploader('Upload an Image', type=['jpg', 'jpeg', 'png'])
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        base_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        base_image = cv2.cvtColor(base_image, cv2.COLOR_BGR2RGB)
        image_name = uploaded_file.name
else:
    filename = image_choice.replace('Sample: ', '')
    base_image = load_image(os.path.join(INPUT_DIR, filename))
    image_name = filename
if base_image is None:
    st.info('👈 Please upload an image or select a sample image from the sidebar to begin.')
    st.stop()
st.sidebar.markdown('### 🧪 Degradation Simulator (Sandbox)')
simulate_degrade = st.sidebar.checkbox('Apply Synthetic Degradation', value=False, help='Add noise/blur to test the restoration capability on clean images.')
working_base = base_image.copy()
reference_clean = None
if simulate_degrade:
    reference_clean = base_image.copy()
    degrade_type = st.sidebar.multiselect('Select Degradations', ['Gaussian Noise', 'Salt & Pepper Noise', 'Gaussian Blur', 'Motion Blur'], default=['Gaussian Noise'])
    if 'Gaussian Noise' in degrade_type:
        g_sigma = st.sidebar.slider('Gaussian Noise (StdDev)', 1.0, 50.0, 15.0)
        working_base = add_gaussian_noise(working_base, sigma=g_sigma)
    if 'Salt & Pepper Noise' in degrade_type:
        sp_density = st.sidebar.slider('S&P Noise Density', 0.01, 0.2, 0.05)
        working_base = add_salt_and_pepper_noise(working_base, density=sp_density)
    if 'Gaussian Blur' in degrade_type:
        gb_kernel = st.sidebar.slider('Gaussian Blur Kernel', 3, 21, 9, step=2)
        gb_sigma = st.sidebar.slider('Gaussian Blur Sigma', 0.5, 5.0, 2.0)
        working_base = add_gaussian_blur(working_base, kernel_size=gb_kernel, sigma=gb_sigma)
    if 'Motion Blur' in degrade_type:
        mb_size = st.sidebar.slider('Motion Blur Kernel Size', 3, 31, 15, step=2)
        mb_angle = st.sidebar.slider('Motion Blur Angle', 0.0, 180.0, 45.0)
        working_base = add_motion_blur(working_base, size=mb_size, angle=mb_angle)
st.sidebar.markdown('### ⚙️ Restoration Mode')
mode_choice = st.sidebar.radio('Control Mode', ['🤖 Automated Pipeline', '🎛️ Manual Tuning Overrides'])
manual_config = None
if mode_choice == '🎛️ Manual Tuning Overrides':
    manual_config = {}
    st.sidebar.markdown('#### 1. Denoising Overrides')
    manual_config['force_median'] = st.sidebar.checkbox('Apply Median Filter', value=False)
    manual_config['median_kernel'] = st.sidebar.slider('Median Kernel size', 3, 9, 3, step=2, disabled=not manual_config['force_median'])
    manual_config['force_bilateral'] = st.sidebar.checkbox('Apply Bilateral Filter', value=False)
    manual_config['bilateral_d'] = st.sidebar.slider('Bilateral Diameter (d)', 3, 15, 9, step=2, disabled=not manual_config['force_bilateral'])
    manual_config['bilateral_sigma_color'] = st.sidebar.slider('Bilateral Sigma Color', 10.0, 150.0, 50.0, disabled=not manual_config['force_bilateral'])
    manual_config['bilateral_sigma_space'] = st.sidebar.slider('Bilateral Sigma Space', 10.0, 150.0, 50.0, disabled=not manual_config['force_bilateral'])
    st.sidebar.markdown('#### 2. Enhancement Overrides')
    manual_config['force_contrast'] = st.sidebar.checkbox('Enable Contrast Boost', value=False)
    manual_config['contrast_method'] = st.sidebar.selectbox('Enhancement Method', ['clahe', 'auto_stretch', 'global_equalize'], format_func=lambda x: {'clahe': 'CLAHE (Adaptive)', 'auto_stretch': 'Auto Contrast Stretching', 'global_equalize': 'Global Histogram Equalization'}[x], disabled=not manual_config['force_contrast'])
    st.sidebar.markdown('#### 3. Sharpening Overrides')
    manual_config['force_sharpen'] = st.sidebar.checkbox('Apply Sharpen Filter', value=False)
    manual_config['sharpen_strength'] = st.sidebar.slider('Sharpening Strength (Alpha)', 0.1, 3.0, 1.0, disabled=not manual_config['force_sharpen'])
    manual_config['sharpen_blur_sigma'] = st.sidebar.slider('Sharpen Smooth Sigma', 0.5, 4.0, 1.0, disabled=not manual_config['force_sharpen'])
pipeline = RestorationPipeline()
restored_image, pipeline_report = pipeline.restore(working_base, manual_config=manual_config)
tab1, tab2, tab3 = st.tabs(['⚡ Workbench Comparison', '📊 Diagnostics & Histograms', '📈 Ground-Truth Benchmarks'])
with tab1:
    st.markdown('### Interactive Workspace')
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='card card-neon-blue'>", unsafe_allow_html=True)
        st.subheader('⚠️ Degraded Input')
        st.image(working_base, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='card card-neon-green'>", unsafe_allow_html=True)
        st.subheader('✨ Restored Output')
        st.image(restored_image, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('### Export Results')
    down_col1, down_col2, _ = st.columns([2, 2, 4])
    with down_col1:
        res_bytes = get_pil_image_download_bytes(restored_image)
        st.download_button(label='⬇️ Download Restored Image', data=res_bytes, file_name=f'restored_{image_name}', mime='image/jpeg', use_container_width=True)
    with down_col2:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(working_base)
        axes[0].set_title('Degraded Input')
        axes[0].axis('off')
        axes[1].imshow(restored_image)
        axes[1].set_title('Restored Output')
        axes[1].axis('off')
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        plt.close()
        st.download_button(label='🖼️ Download Side-by-Side Canvas', data=buf.getvalue(), file_name=f'comparison_{image_name}', mime='image/png', use_container_width=True)
with tab2:
    st.markdown('### Quality Diagnostics & Visual Summaries')
    init_diag = pipeline_report['initial_diagnostics']
    post_diag = pipeline_report['post_diagnostics']
    col_stat1, col_stat2, col_stat3 = st.columns(3)
    with col_stat1:
        st.markdown("<div class='card card-neon-purple'>", unsafe_allow_html=True)
        st.markdown("<div class='metric-label'>Noise Level (Est. Sigma)</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-value'>{init_diag['noise_level']:.2f} → {post_diag['noise_level']:.2f}</div>", unsafe_allow_html=True)
        diff_noise = init_diag['noise_level'] - post_diag['noise_level']
        if diff_noise > 0.1:
            st.markdown(f"<div class='metric-delta-pos'>▼ Denoised by {diff_noise:.2f} units ({diff_noise / init_diag['noise_level'] * 100:.1f}% reduction)</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='metric-delta-neg'>No significant noise change</div>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with col_stat2:
        st.markdown("<div class='card card-neon-purple'>", unsafe_allow_html=True)
        st.markdown("<div class='metric-label'>Sharpness (Laplacian Var)</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-value'>{init_diag['blur_score']:.1f} → {post_diag['blur_score']:.1f}</div>", unsafe_allow_html=True)
        diff_blur = post_diag['blur_score'] - init_diag['blur_score']
        if diff_blur > 5.0:
            st.markdown(f"<div class='metric-delta-pos'>▲ Sharpness boosted by {diff_blur:.1f} units</div>", unsafe_allow_html=True)
        elif diff_blur < -5.0:
            st.markdown(f"<div class='metric-delta-neg'>▼ Smoothed (denoising applied) by {-diff_blur:.1f} units</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='metric-delta-pos'>Sharpness stable</div>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with col_stat3:
        st.markdown("<div class='card card-neon-purple'>", unsafe_allow_html=True)
        st.markdown("<div class='metric-label'>Contrast Standard Dev</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-value'>{init_diag['contrast_std']:.1f} → {post_diag['contrast_std']:.1f}</div>", unsafe_allow_html=True)
        diff_contrast = post_diag['contrast_std'] - init_diag['contrast_std']
        if abs(diff_contrast) > 1.0:
            st.markdown(f"<div class='metric-delta-pos'>Contrast range optimized (delta: {diff_contrast:+.1f})</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='metric-delta-pos'>Contrast stable</div>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    chart_col, log_col = st.columns([3, 2])
    with chart_col:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        fig_hist = render_matplotlib_hist(working_base, restored_image)
        st.pyplot(fig_hist)
        st.markdown('</div>', unsafe_allow_html=True)
    with log_col:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader('📝 Pipeline Execution Log')
        if pipeline_report['applied_steps']:
            for idx, step in enumerate(pipeline_report['applied_steps']):
                st.success(f'**Stage {idx + 1}**: {step}')
        else:
            st.info('No modifications were triggered by the pipeline.')
        st.markdown('</div>', unsafe_allow_html=True)
with tab3:
    st.markdown('### Ground-Truth Reference Evaluation')
    if not simulate_degrade:
        st.warning('⚠️ Reference evaluations are only available in **Degradation Simulator (Sandbox) Mode**.')
        st.info("Check **'Apply Synthetic Degradation'** in the sidebar to simulate noisy/blurry conditions on a clean image. This allows comparing the restored image directly back to the original clean ground-truth reference.")
    else:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown('Evaluating the restoration quality against the **original, clean reference ground truth**:')
        deg_mse = compute_mse(reference_clean, working_base)
        deg_psnr = compute_psnr(reference_clean, working_base)
        deg_ssim = compute_ssim(reference_clean, working_base)
        rest_mse = compute_mse(reference_clean, restored_image)
        rest_psnr = compute_psnr(reference_clean, restored_image)
        rest_ssim = compute_ssim(reference_clean, restored_image)
        c_m1, c_m2, c_m3 = st.columns(3)
        with c_m1:
            st.metric(label='Peak Signal-to-Noise Ratio (PSNR)', value=f'{rest_psnr:.2f} dB', delta=f'{rest_psnr - deg_psnr:+.2f} dB (Higher is better)')
        with c_m2:
            st.metric(label='Mean Squared Error (MSE)', value=f'{rest_mse:.2f}', delta=f'{rest_mse - deg_mse:+.2f} (Lower is better)', delta_color='inverse')
        with c_m3:
            st.metric(label='Structural Similarity (SSIM)', value=f'{rest_ssim:.4f}', delta=f'{rest_ssim - deg_ssim:+.4f} (Higher is better)')
        st.markdown('</div>', unsafe_allow_html=True)
        st.subheader('🔍 Visual Difference Map')
        st.write('Below is the magnified absolute difference map between the clean reference and the restored image (left) vs degraded image (right). Darker means closer to original.')
        diff_deg = cv2.absdiff(to_grayscale(reference_clean), to_grayscale(working_base))
        diff_rest = cv2.absdiff(to_grayscale(reference_clean), to_grayscale(restored_image))
        
        # Magnify difference maps relative to the maximum degradation error to make them clearly visible
        max_diff = float(np.max(diff_deg))
        if max_diff > 0:
            diff_deg_scaled = np.clip(diff_deg.astype(np.float32) * (255.0 / max_diff), 0, 255).astype(np.uint8)
            diff_rest_scaled = np.clip(diff_rest.astype(np.float32) * (255.0 / max_diff), 0, 255).astype(np.uint8)
        else:
            diff_deg_scaled = diff_deg.copy()
            diff_rest_scaled = diff_rest.copy()

        diff_deg_color = cv2.applyColorMap(diff_deg_scaled, cv2.COLORMAP_HOT)
        diff_rest_color = cv2.applyColorMap(diff_rest_scaled, cv2.COLORMAP_HOT)
        
        # Convert BGR (OpenCV default colormap output) to RGB for correct Streamlit display
        diff_deg_color_rgb = cv2.cvtColor(diff_deg_color, cv2.COLOR_BGR2RGB)
        diff_rest_color_rgb = cv2.cvtColor(diff_rest_color, cv2.COLOR_BGR2RGB)
        
        col_diff1, col_diff2 = st.columns(2)
        with col_diff1:
            st.image(diff_rest_color_rgb, caption='Restoration Error Map (Normalized to initial error)', use_container_width=True)
        with col_diff2:
            st.image(diff_deg_color_rgb, caption='Degradation Error Map (Original Error Normalized)', use_container_width=True)