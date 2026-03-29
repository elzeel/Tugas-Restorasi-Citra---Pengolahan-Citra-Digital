import cv2
import numpy as np
from scipy.signal import convolve2d
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import mean_squared_error as mse
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time

# KONFIGURASI
IMAGE_PATH = "Minggu 6/nailong.jpg"

# 1. LOAD & DEGRADASI

def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Citra tidak ditemukan: {path}")
    return img.astype(np.float64) / 255.0

def create_motion_blur_psf(length=15, angle=30):
    psf = np.zeros((length, length))
    center = length // 2
    angle_rad = np.deg2rad(angle)
    for i in range(length):
        offset = i - center
        x = int(round(center + offset * np.cos(angle_rad)))
        y = int(round(center + offset * np.sin(angle_rad)))
        if 0 <= x < length and 0 <= y < length:
            psf[y, x] = 1.0
    psf /= psf.sum()
    return psf

def apply_motion_blur(img, psf):
    return convolve2d(img, psf, mode='same', boundary='wrap')

def add_gaussian_noise(img, sigma=20/255):
    return np.clip(img + np.random.normal(0, sigma, img.shape), 0, 1)

def add_salt_pepper_noise(img, prob=0.05):
    noisy = img.copy()
    noisy[np.random.rand(*img.shape) < prob / 2] = 1.0
    noisy[np.random.rand(*img.shape) < prob / 2] = 0.0
    return noisy

# 2. ESTIMASI PSF

def estimate_psf(length=15, angle=30):
    return create_motion_blur_psf(length, angle)

def estimate_psf_inaccurate(length=12, angle=25):
    return create_motion_blur_psf(length, angle)

# 3. METODE RESTORASI

def inverse_filter(degraded, psf, epsilon=1e-3):
    G = np.fft.fft2(degraded)
    H = np.fft.fft2(psf, s=degraded.shape)
    H_safe = np.where(np.abs(H) < epsilon, epsilon, H)
    restored = np.real(np.fft.ifft2(G / H_safe))
    return np.clip(restored, 0, 1)

def wiener_filter(degraded, psf, K=0.01):
    G = np.fft.fft2(degraded)
    H = np.fft.fft2(psf, s=degraded.shape)
    H_conj = np.conj(H)
    W = H_conj / (np.abs(H)**2 + K)
    restored = np.real(np.fft.ifft2(W * G))
    return np.clip(restored, 0, 1)

def lucy_richardson(degraded, psf, iterations=30):
    psf_mirror = psf[::-1, ::-1]
    u = np.clip(degraded.copy(), 1e-6, None)
    for _ in range(iterations):
        conv = np.clip(convolve2d(u, psf, mode='same', boundary='wrap'), 1e-6, None)
        ratio = degraded / conv
        u = u * convolve2d(ratio, psf_mirror, mode='same', boundary='wrap')
        u = np.clip(u, 0, 1)
    return u

# 4. EVALUASI

def edge_map(img):
    img_uint8 = (img * 255).astype(np.uint8)
    sx = cv2.Sobel(img_uint8, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(img_uint8, cv2.CV_64F, 0, 1, ksize=3)
    return np.hypot(sx, sy)

def edge_preservation_score(original, restored):
    e_orig = edge_map(original).flatten()
    e_rest = edge_map(restored).flatten()
    return np.corrcoef(e_orig, e_rest)[0, 1]

def ringing_score(original, restored):
    grad = edge_map(original)
    smooth_mask = grad < np.percentile(grad, 30)
    residual = np.abs(restored - original)
    return residual[smooth_mask].std()

def evaluate(original, restored, method_name, time_elapsed):
    psnr_val = psnr(original, restored, data_range=1.0)
    mse_val  = mse(original, restored)
    ssim_val = ssim(original, restored, data_range=1.0)
    ep_val   = edge_preservation_score(original, restored)
    ring_val = ringing_score(original, restored)
    print(f"  [{method_name}]")
    print(f"    PSNR: {psnr_val:.2f} dB | MSE: {mse_val:.5f} | SSIM: {ssim_val:.4f}")
    print(f"    EdgePres: {ep_val:.4f} | Ringing: {ring_val:.5f} | Waktu: {time_elapsed:.3f}s")
    return {
        "method": method_name,
        "PSNR": psnr_val, "MSE": mse_val, "SSIM": ssim_val,
        "EdgePres": ep_val, "Ringing": ring_val, "Time": time_elapsed
    }

# 5. ANALISIS AKURASI PSF

def analyze_psf_accuracy(original, degraded, psf_true, psf_inaccurate):
    print("\n" + "="*65)
    print("ANALISIS PENGARUH AKURASI ESTIMASI PSF")
    print("="*65)
    results = {}
    for label, psf in [("PSF Akurat (pjg=15, sudut=30°)", psf_true),
                        ("PSF Tidak Akurat (pjg=12, sudut=25°)", psf_inaccurate)]:
        t0 = time.time()
        r = wiener_filter(degraded, psf, K=0.01)
        res = evaluate(original, r, label, time.time() - t0)
        res["image"] = r
        results[label] = res

    r1 = results["PSF Akurat (pjg=15, sudut=30°)"]
    r2 = results["PSF Tidak Akurat (pjg=12, sudut=25°)"]
    print(f"\n  Delta PSNR    : {r1['PSNR'] - r2['PSNR']:+.2f} dB")
    print(f"  Delta SSIM    : {r1['SSIM'] - r2['SSIM']:+.4f}")
    print(f"  Delta Ringing : {r2['Ringing'] - r1['Ringing']:+.5f}")
    return results

# OUTPUT 01: Citra asli + 3 degradasi

def save_01_degradasi(original, degraded_imgs, degradation_names):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5),
                             gridspec_kw={'wspace': 0.08})
    fig.suptitle("01 – Citra Asli & Variasi Degradasi",
                 fontsize=13, fontweight='bold', y=1.01)

    all_imgs   = [original] + degraded_imgs
    all_titles = ["Citra Asli (Original)"] + degradation_names

    for ax, img, title in zip(axes, all_imgs, all_titles):
        ax.imshow(img, cmap='gray', vmin=0, vmax=1)
        ax.set_title(title, fontsize=9, fontweight='bold', pad=5)
        ax.axis('off')

    plt.savefig("01_degradasi.png", dpi=150, bbox_inches='tight', facecolor='white')
    plt.show()
    plt.close()
    print("  Disimpan: 01_degradasi.png")

# OUTPUT 02-04: Restorasi + Edge Map + Spektrum per skenario

def save_02_04_restorasi(original, degraded_imgs, all_results, degradation_names):

    for idx, (deg_name, degraded, results) in enumerate(
            zip(degradation_names, degraded_imgs, all_results), start=2):

        fig = plt.figure(figsize=(18, 9))
        fig.suptitle(f"0{idx} – Restorasi: {deg_name}",
                     fontsize=13, fontweight='bold', y=1.01)

        gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.1)

        col_titles = ["Degraded", "Inverse Filter", "Wiener Filter", "Lucy-Richardson"]
        images_row1 = [degraded] + [r["image"] for r in results]

        # Baris 1: citra grayscale + metrik
        for col, (img, title) in enumerate(zip(images_row1, col_titles)):
            ax = fig.add_subplot(gs[0, col])
            ax.imshow(img, cmap='gray', vmin=0, vmax=1)
            ax.set_title(title, fontsize=9, fontweight='bold', pad=5)
            ax.axis('off')
            if col > 0:
                r = results[col - 1]
                caption = (f"PSNR : {r['PSNR']:.2f} dB\n"
                           f"MSE  : {r['MSE']:.5f}\n"
                           f"SSIM : {r['SSIM']:.4f}\n"
                           f"EdgePres: {r['EdgePres']:.4f}\n"
                           f"Ringing : {r['Ringing']:.5f}\n"
                           f"Waktu: {r['Time']:.3f}s")
                ax.set_xlabel(caption, fontsize=6.5, labelpad=4,
                              ha='center', fontfamily='monospace', color='black')
            else:
                ax.set_xlabel("(citra degraded)", fontsize=7,
                              labelpad=4, ha='center', color='gray')

        # Baris 2: kolom 0-2 = edge map, kolom 3 = spektrum frekuensi
        row2_titles = [
            ("Edge Map – Degraded",       edge_map(degraded),          'hot'),
            ("Edge Map – Inverse Filter", edge_map(results[0]["image"]), 'hot'),
            ("Edge Map – Wiener Filter",  edge_map(results[1]["image"]), 'hot'),
            ("Spektrum Frekuensi – Degraded",
             np.log(1 + np.abs(np.fft.fftshift(np.fft.fft2(degraded)))), 'hot'),
        ]

        for col, (title, data, cmap) in enumerate(row2_titles):
            ax = fig.add_subplot(gs[1, col])
            ax.imshow(data, cmap=cmap)
            ax.set_title(title, fontsize=8, fontweight='bold', pad=5)
            ax.axis('off')

        fname = f"0{idx}_restorasi_deg{idx-1}.png"
        plt.savefig(fname, dpi=150, bbox_inches='tight', facecolor='white')
        plt.show()
        plt.close()
        print(f"  Disimpan: {fname}")
        
# OUTPUT 05: Bar chart PSNR & SSIM

def save_05_perbandingan_metrik(all_results, degradation_names):
    method_names  = ["Inverse Filter", "Wiener Filter", "Lucy-Richardson"]
    deg_short     = ["Motion Blur", "MB + Gaussian", "MB + Salt&Pep"]
    colors        = ['#4878CF', '#6ACC65', '#D65F5F']
    x             = np.arange(len(deg_short))
    width         = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(16, 5),
                             gridspec_kw={'wspace': 0.35})
    fig.suptitle("05 – Perbandingan Metrik: PSNR, SSIM, Edge Preservation",
                 fontsize=13, fontweight='bold')

    metrics = [
        ("PSNR (dB)",        "PSNR",     "PSNR (dB)"),
        ("SSIM",             "SSIM",     "SSIM"),
        ("Edge Preservation","EdgePres", "Korelasi"),
    ]

    for ax, (title, key, ylabel) in zip(axes, metrics):
        for i, (mname, color) in enumerate(zip(method_names, colors)):
            vals = [all_results[d][i][key] for d in range(3)]
            bars = ax.bar(x + i * width, vals, width, label=mname,
                          color=color, alpha=0.85, edgecolor='white')
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f"{v:.2f}", ha='center', va='bottom',
                        fontsize=7, fontweight='bold')

        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xticks(x + width)
        ax.set_xticklabels(deg_short, fontsize=8)
        ax.legend(fontsize=7.5)
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.savefig("05_perbandingan_metrik.png", dpi=150,
                bbox_inches='tight', facecolor='white')
    plt.show()
    plt.close()
    print("  Disimpan: 05_perbandingan_metrik.png")

# OUTPUT 06: Profil intensitas horizontal

def save_06_profil_intensitas(original, degraded_imgs, all_results, degradation_names):
    method_names = ["Inverse Filter", "Wiener Filter", "Lucy-Richardson"]
    colors_m     = ['#D65F5F', '#4878CF', '#6ACC65']
    deg_short    = ["Motion Blur", "MB + Gaussian", "MB + Salt&Pepper"]

    # Ambil baris tengah citra untuk profil
    row_idx = original.shape[0] // 2

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5),
                             gridspec_kw={'wspace': 0.3})
    fig.suptitle("06 – Profil Intensitas Horizontal (Baris Tengah)",
                 fontsize=13, fontweight='bold')

    for col, (deg_name, degraded, results, short) in enumerate(
            zip(degradation_names, degraded_imgs, all_results, deg_short)):

        ax = axes[col]
        ax.plot(original[row_idx, :], color='black', lw=1.5,
                label='Original', zorder=5)
        ax.plot(degraded[row_idx, :], color='gray', lw=1,
                linestyle='--', label='Degraded', alpha=0.7)

        for r, color in zip(results, colors_m):
            ax.plot(r["image"][row_idx, :], color=color, lw=1,
                    label=r["method"].split(" (")[0], alpha=0.85)

        ax.set_title(short, fontsize=9, fontweight='bold')
        ax.set_xlabel("Posisi Piksel (kolom)", fontsize=8)
        ax.set_ylabel("Intensitas" if col == 0 else "", fontsize=8)
        ax.set_xlim(0, original.shape[1])
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=6.5, loc='upper right')
        ax.grid(alpha=0.25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.savefig("06_profil_intensitas.png", dpi=150,
                bbox_inches='tight', facecolor='white')
    plt.show()
    plt.close()
    print("  Disimpan: 06_profil_intensitas.png")

# OUTPUT 07: Waktu komputasi

def save_07_waktu_komputasi(all_results, degradation_names):
    method_names = ["Inverse Filter", "Wiener Filter", "Lucy-Richardson"]
    deg_short    = ["Motion Blur", "MB + Gaussian", "MB + Salt&Pep"]
    colors       = ['#4878CF', '#6ACC65', '#D65F5F']
    x            = np.arange(len(deg_short))
    width        = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("07 – Perbandingan Waktu Komputasi",
                 fontsize=13, fontweight='bold')

    for i, (mname, color) in enumerate(zip(method_names, colors)):
        vals = [all_results[d][i]["Time"] for d in range(3)]
        bars = ax.bar(x + i * width, vals, width, label=mname,
                      color=color, alpha=0.85, edgecolor='white')
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.001,
                    f"{v:.3f}s", ha='center', va='bottom',
                    fontsize=8, fontweight='bold')

    ax.set_ylabel("Waktu (detik)", fontsize=10)
    ax.set_xticks(x + width)
    ax.set_xticklabels(deg_short, fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.savefig("07_waktu_komputasi.png", dpi=150,
                bbox_inches='tight', facecolor='white')
    plt.show()
    plt.close()
    print("  Disimpan: 07_waktu_komputasi.png")

# CONSOLE OUTPUT

def print_summary_table(all_results, degradation_names):
    print("\n" + "="*95)
    print(f"{'TABEL PERBANDINGAN METRIK':^95}")
    print("="*95)
    print(f"{'Degradasi':<32} {'Metode':<28} {'PSNR':>7} {'SSIM':>7} "
          f"{'EdgePres':>9} {'Ringing':>9} {'Waktu':>7}")
    print("-"*95)
    for deg_name, results in zip(degradation_names, all_results):
        for r in results:
            print(f"{deg_name:<32} {r['method']:<28} "
                  f"{r['PSNR']:>7.2f} {r['SSIM']:>7.4f} "
                  f"{r['EdgePres']:>9.4f} {r['Ringing']:>9.5f} {r['Time']:>7.3f}s")
        print("-"*95)

def print_analysis(all_results, degradation_names):
    print("\n" + "="*70)
    print("ANALISIS & KESIMPULAN")
    print("="*70)
    for deg_name, results in zip(degradation_names, all_results):
        best_psnr = max(results, key=lambda r: r["PSNR"])
        best_ep   = max(results, key=lambda r: r["EdgePres"])
        best_ring = min(results, key=lambda r: r["Ringing"])
        print(f"\n>> {deg_name}")
        print(f"   PSNR terbaik      : {best_psnr['method']} ({best_psnr['PSNR']:.2f} dB)")
        print(f"   Edge preservation : {best_ep['method']} (corr={best_ep['EdgePres']:.4f})")
        print(f"   Ringing terkecil  : {best_ring['method']} (score={best_ring['Ringing']:.5f})")
    print("\nREKOMENDASI PIPELINE:")
    print("  - Motion blur saja        → Wiener Filter (PSNR tinggi, stabil)")
    print("  - Motion blur + Gaussian  → Wiener Filter (K disesuaikan σ noise)")
    print("  - Motion blur + Salt&Pep  → Lucy-Richardson (robust thd outlier)")
    print("\nCATATAN AKURASI PSF:")
    print("  - PSF meleset → PSNR turun & ringing artifacts meningkat")
    print("  - Estimasi PSF akurat adalah kunci kualitas restorasi")

# MAIN

def main():
    print("=" * 65)
    print("  Pipeline Restorasi Citra - Motion Blur & Noise")
    print("  24343025 Siti Nurhaliza")
    print("=" * 65)

    print(f"\n[1] Memuat citra: {IMAGE_PATH}")
    original = load_image(IMAGE_PATH)
    print(f"    Ukuran: {original.shape}")

    PSF_LENGTH, PSF_ANGLE = 15, 30
    psf_true       = estimate_psf(PSF_LENGTH, PSF_ANGLE)
    psf_inaccurate = estimate_psf_inaccurate(12, 25)

    print("\n[2] Membuat variasi degradasi...")
    deg1 = apply_motion_blur(original, psf_true)
    deg2 = add_gaussian_noise(apply_motion_blur(original, psf_true), sigma=20/255)
    deg3 = add_salt_pepper_noise(apply_motion_blur(original, psf_true), prob=0.05)

    degraded_imgs     = [deg1, deg2, deg3]
    degradation_names = [
        "Motion Blur (30°, 15px)",
        "Motion Blur + Gaussian (σ=20)",
        "Motion Blur + Salt&Pepper (5%)"
    ]

    print("\n[3-4] Restorasi & Evaluasi...")
    all_results = []
    for deg_name, degraded in zip(degradation_names, degraded_imgs):
        print(f"\n  >> {deg_name}")
        results = []
        for method_fn, method_name in [
            (lambda d: inverse_filter(d, psf_true),        "Inverse Filter"),
            (lambda d: wiener_filter(d, psf_true, K=0.01), "Wiener Filter (K=0.01)"),
            (lambda d: lucy_richardson(d, psf_true, 30),   "Lucy-Richardson (30 iter)"),
        ]:
            t0 = time.time()
            restored = method_fn(degraded)
            r = evaluate(original, restored, method_name, time.time() - t0)
            r["image"] = restored
            results.append(r)
        all_results.append(results)

    print_summary_table(all_results, degradation_names)
    print_analysis(all_results, degradation_names)

    # Analisis PSF
    analyze_psf_accuracy(original, deg1, psf_true, psf_inaccurate)

    # Simpan 7 file gambar
    print("\n[Output] Menyimpan 7 file gambar...")
    save_01_degradasi(original, degraded_imgs, degradation_names)
    save_02_04_restorasi(original, degraded_imgs, all_results, degradation_names)
    save_05_perbandingan_metrik(all_results, degradation_names)
    save_06_profil_intensitas(original, degraded_imgs, all_results, degradation_names)
    save_07_waktu_komputasi(all_results, degradation_names)

    print("\n Selesai! 7 file gambar tersimpan di direktori yang sama.")
    print("  01_degradasi.png")
    print("  02_restorasi_deg1.png")
    print("  03_restorasi_deg2.png")
    print("  04_restorasi_deg3.png")
    print("  05_perbandingan_metrik.png")
    print("  06_profil_intensitas.png")
    print("  07_waktu_komputasi.png")

if __name__ == "__main__":
    main()