# AI Image Restoration Batch Report

This report lists the automatically diagnosed quality metrics and the corresponding restoration stages applied to your historical photo dataset.

### 📊 Metrics Guide
- **Estimated Noise (Sigma)**: Represents high-frequency noise (like film grain or scanner dust). A bilateral or median denoising filter is triggered for values above `3.0` to smooth out noise while preserving edges.
- **Sharpness Score (Laplacian Var)**: Measures the quantity of distinct edges. A value below `120` indicates blur, automatically triggering an unsharp mask filter to restore details (unless noise is extremely high).

---

### 📈 Batch Restoration Results

| Image Name | Noise (Before) | Noise (After) | Sharpness (Before) | Sharpness (After) | Applied Restoration Stages |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **old_photo_01.jpg** | 0.42 | 0.86 | 23 | 66 | Unsharp Masking Sharpen (strength=1.0) |
| **old_photo_02.jpg** | 1.06 | 1.06 | 152 | 152 | None (Optimal Quality) |
| **old_photo_03.jpg** | 2.33 | 2.33 | 857 | 857 | None (Optimal Quality) |
| **old_photo_04.jpg** | 1.53 | 1.53 | 463 | 463 | None (Optimal Quality) |
| **old_photo_05.jpg** | 6.66 | 4.73 | 3534 | 2520 | Bilateral Denoising (d=9, sc=50.0, ss=50.0) |
| **old_photo_06.jpg** | 4.67 | 2.70 | 1809 | 1148 | Bilateral Denoising (d=9, sc=50.0, ss=50.0) |
| **old_photo_07.jpg** | 3.84 | 2.05 | 1384 | 806 | Bilateral Denoising (d=9, sc=50.0, ss=50.0) |
| **old_photo_08.jpeg** | 1.20 | 1.20 | 481 | 481 | None (Optimal Quality) |
| **old_photo_09.jpeg** | 4.03 | 2.76 | 1871 | 1192 | Bilateral Denoising (d=9, sc=50.0, ss=50.0) |
| **old_photo_10.jpg** | 2.14 | 2.14 | 1000 | 1000 | None (Optimal Quality) |
| **old_photo_11.jpg** | 0.63 | 1.27 | 82 | 259 | Unsharp Masking Sharpen (strength=1.0) |
| **old_photo_12.jpg** | 0.90 | 1.77 | 110 | 342 | Unsharp Masking Sharpen (strength=1.0) |
| **old_photo_13.jpg** | 0.47 | 0.95 | 86 | 220 | Unsharp Masking Sharpen (strength=1.0) |
| **old_photo_14.jpg** | 3.55 | 2.05 | 1143 | 615 | Bilateral Denoising (d=9, sc=50.0, ss=50.0) |
| **old_photo_15.jpg** | 1.62 | 1.62 | 319 | 319 | None (Optimal Quality) |
| **old_photo_16.jpg** | 0.67 | 1.28 | 113 | 315 | Unsharp Masking Sharpen (strength=1.0) |
| **old_photo_18.jpg** | 2.03 | 2.03 | 839 | 839 | None (Optimal Quality) |
| **old_photo_19.jpg** | 0.75 | 0.75 | 158 | 158 | None (Optimal Quality) |
| **old_photo_20.jpg** | 4.98 | 2.37 | 1608 | 691 | Bilateral Denoising (d=9, sc=50.0, ss=50.0) |
| **old_photo_21.jpg** | 1.56 | 1.56 | 322 | 322 | None (Optimal Quality) |
| **old_photo_22.jpg** | 0.73 | 0.73 | 158 | 158 | None (Optimal Quality) |
| **old_photo_23.jpg** | 2.37 | 2.37 | 1284 | 1284 | None (Optimal Quality) |
| **old_photo_24.jpg** | 7.02 | 3.03 | 2566 | 1250 | Bilateral Denoising (d=9, sc=50.0, ss=50.0) |
| **old_photo_25.jpg** | 4.46 | 3.07 | 2186 | 1357 | Bilateral Denoising (d=9, sc=50.0, ss=50.0) |
| **old_photo_26.jpg** | 4.98 | 2.42 | 1488 | 772 | Bilateral Denoising (d=9, sc=50.0, ss=50.0) |
| **old_photo_27.jpg** | 5.74 | 3.05 | 2288 | 1231 | Bilateral Denoising (d=9, sc=50.0, ss=50.0) |
| **old_photo_28.jpg** | 5.49 | 3.53 | 3107 | 2475 | Bilateral Denoising (d=9, sc=50.0, ss=50.0) |
| **old_photo_29.jpg** | 0.62 | 1.24 | 71 | 212 | Unsharp Masking Sharpen (strength=1.0) |