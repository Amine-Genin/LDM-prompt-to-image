from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageChops

ROOT = Path(r"C:\Users\ayman\Desktop\AYMAN\LDM-prompt-to-image")
FIG_DIR = ROOT / "rapport" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

LOGO_SRC = Path(r"C:\Users\ayman\.gemini\antigravity\brain\dc96480f-d21f-4f49-851c-a74f06e4e4d9\.user_uploaded\media_1798141459927_6a315b08.png")
LOSS_JSON = ROOT / "backend" / "lora_weights" / "zellige_m2i_r8" / "training_loss.json"
GEN_DIR = ROOT / "backend" / "outputs" / "generated"
DATASET_DIR = ROOT / "backend" / "datasets" / "zellige_m2i"
LORA_CMP_DIR = ROOT / "backend" / "outputs" / "lora_comparisons" / "lora_cmp_20261224_192832_1d679a"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
})


def crop_ump_logo() -> None:
    with Image.open(LOGO_SRC) as im:
        rgba = im.convert("RGBA")
        # Composite transparent logo cleanly onto a pure white RGB background
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(white_bg, rgba).convert("RGB")
        # Compute bounding box of non-white pixels on composited image
        white_rgb = Image.new("RGB", composited.size, (255, 255, 255))
        diff = ImageChops.difference(composited, white_rgb)
        gray = diff.convert("L").point(lambda p: 255 if p > 12 else 0)
        bbox = gray.getbbox()
        if bbox:
            pad = 14
            x0 = max(0, bbox[0] - pad)
            y0 = max(0, bbox[1] - pad)
            x1 = min(composited.width, bbox[2] + pad)
            y1 = min(composited.height, bbox[3] + pad)
            cropped = composited.crop((x0, y0, x1, y1))
        else:
            cropped = composited
        out = FIG_DIR / "logo_ump.png"
        cropped.save(out, format="PNG")
        print(f"Saved {out} ({cropped.size[0]}x{cropped.size[1]})")


def make_lora_loss_figures() -> None:
    data = json.loads(LOSS_JSON.read_text(encoding="utf-8"))
    hist = data["history"]
    steps = np.array([h["step"] for h in hist], dtype=np.int32)
    raw = np.array([h["loss"] for h in hist], dtype=np.float64)
    ema = np.array([h["smoothed_loss"] for h in hist], dtype=np.float64)
    lrs = np.array([h["lr"] for h in hist], dtype=np.float64)

    # 1. Two-panel loss + LR curve (academic light theme)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.8, 5.8), dpi=220,
        gridspec_kw={"height_ratios": [2.7, 1.0]}, sharex=True
    )
    fig.patch.set_facecolor("white")

    ax1.plot(steps, raw, color="#3b82f6", alpha=0.28, linewidth=1.0, label="Loss MSE brute (espace latent)")
    ax1.plot(steps, ema, color="#0b3d66", linewidth=2.1, label="Moyenne mobile exponentielle (EMA, $\\alpha=0{,}1$)")
    ax1.axhline(np.median(raw), color="#0e7490", linestyle="--", linewidth=1.1,
                label=f"Médiane globale ({np.median(raw):.4f})")
    ax1.set_ylabel("Erreur quadratique moyenne (MSE)", fontsize=10, color="#1e293b")
    ax1.set_title(
        "Convergence du fine-tuning LoRA zellige_m2i_r8 (r=8, $\\alpha$=16, 500 étapes, RTX 4060 Ti)",
        fontsize=11, fontweight="bold", color="#0b3d66", pad=10
    )
    ax1.grid(color="#e2e8f0", linestyle="--", linewidth=0.7)
    ax1.set_ylim(0, max(raw) * 1.15)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.3)
    ax1.tick_params(colors="#334155", labelsize=8.5)

    # Annotate global maximum spike clearly away from legend
    idx_max = int(np.argmax(raw))
    ax1.annotate(
        f"Pic : {raw[idx_max]:.3f}\n(étape {steps[idx_max]})",
        xy=(steps[idx_max], raw[idx_max]),
        xytext=(steps[idx_max] + 22, raw[idx_max] - 0.04),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
        fontsize=8, color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fecaca", lw=0.7),
    )

    ax2.plot(steps, lrs * 1e4, color="#0e7490", linewidth=2.0)
    ax2.fill_between(steps, lrs * 1e4, color="#0e7490", alpha=0.10)
    ax2.set_xlabel("Étapes d'optimisation (steps)", fontsize=10, color="#1e293b")
    ax2.set_ylabel("LR ($\\times 10^{-4}$)", fontsize=9.5, color="#1e293b")
    ax2.set_title("Ordonnanceur Cosinus (CosineAnnealingLR)", fontsize=9.5, color="#334155", pad=5)
    ax2.grid(color="#e2e8f0", linestyle="--", linewidth=0.7)
    ax2.tick_params(colors="#334155", labelsize=8.5)
    ax2.set_xlim(1, 500)

    plt.tight_layout()
    out1 = FIG_DIR / "lora_loss_analysis.png"
    fig.savefig(out1, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out1}")

    # 2. Boxplot by training phase (log scale to visualize distribution clearly!)
    bins = [(0, 50, "1–50"), (50, 100, "51–100"), (100, 200, "101–200"),
            (200, 300, "201–300"), (300, 400, "301–400"), (400, 500, "401–500")]
    segments = [raw[a:b] for a, b, _ in bins]
    labels = [lbl for _, _, lbl in bins]

    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=220)
    fig.patch.set_facecolor("white")
    bp = ax.boxplot(
        segments, tick_labels=labels, patch_artist=True, showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="#dc2626", markeredgecolor="#991b1b", markersize=5),
        medianprops=dict(color="#0b3d66", linewidth=1.8),
        flierprops=dict(marker="o", markersize=3, markerfacecolor="#64748b", alpha=0.55, markeredgecolor="none"),
    )
    palette = ["#dbeafe", "#bfdbfe", "#bae6fd", "#a5f3fc", "#99f6e4", "#bbf7d0"]
    for patch, col in zip(bp["boxes"], palette):
        patch.set_facecolor(col)
        patch.set_edgecolor("#0b3d66")
        patch.set_linewidth(0.9)

    ax.set_yscale("log")
    ax.set_xlabel("Tranche d'étapes d'optimisation", fontsize=10, color="#1e293b")
    ax.set_ylabel("Loss MSE (échelle logarithmique)", fontsize=10, color="#1e293b")
    ax.set_title(
        "Distribution de la loss MSE par phase d'entraînement (médiane en bleu, moyenne en losange rouge)",
        fontsize=10.5, fontweight="bold", color="#0b3d66", pad=10
    )
    ax.grid(axis="y", which="both", color="#e2e8f0", linestyle="--", linewidth=0.6)
    ax.tick_params(colors="#334155", labelsize=8.8)

    plt.tight_layout()
    out2 = FIG_DIR / "lora_loss_boxplot.png"
    fig.savefig(out2, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out2}")


def make_dataset_grid() -> None:
    # 5 pattern families x 2 palettes = 10 representative samples
    picks = [
        ("img01.png", "Khatam 8 branches\n(Fès cobalt)"),
        ("img02.png", "Khatam 8 branches\n(Marrakech)"),
        ("img06.png", "Rosace 12 branches\n(Fès cobalt)"),
        ("img07.png", "Rosace 12 branches\n(Marrakech)"),
        ("img13.png", "Grille octogonale\n(Meknès émeraude)"),
        ("img14.png", "Grille octogonale\n(Chefchaouen)"),
        ("img16.png", "Médaillon 16 branches\n(Fès cobalt)"),
        ("img20.png", "Médaillon 16 branches\n(Alhambra)"),
        ("img22.png", "Chevron entrelacé\n(Marrakech)"),
        ("img25.png", "Chevron entrelacé\n(Alhambra)"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(10.5, 5.5), dpi=200)
    fig.patch.set_facecolor("white")
    for ax, (fname, caption) in zip(axes.flat, picks):
        with Image.open(DATASET_DIR / fname) as im:
            ax.imshow(im)
        ax.set_title(f"{fname}\n{caption}", fontsize=7.6, color="#1e293b", pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#94a3b8")
            sp.set_linewidth(0.7)
    fig.suptitle(
        "Échantillons représentatifs du dataset zellige_m2i (40 images RGB 512×512, token rare <sks>)",
        fontsize=11, fontweight="bold", color="#0b3d66", y=0.985
    )
    plt.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.03, wspace=0.14, hspace=0.38)
    out = FIG_DIR / "dataset_zellige_grid.png"
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_generated_gallery() -> None:
    picks = [
        ("gen_20261224_184954_0773a2.png", "Architecture marocaine\n(gen_..._0773a2.png)"),
        ("gen_20261224_185012_f65066.png", "Paysage impressionniste\n(gen_..._f65066.png)"),
        ("gen_20261224_185025_1e81ec.png", "Serre sci-fi concept art\n(gen_..._1e81ec.png)"),
        ("gen_20261224_193201_afb7c6.png", "Nature morte (pomme)\n(gen_..._afb7c6.png)"),
        ("gen_20261224_185237_76274e.png", "Portrait félin réaliste\n(gen_..._76274e.png)"),
        ("gen_20261224_185913_dba12f.png", "Chiot en extérieur\n(gen_..._dba12f.png)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 7.6), dpi=200)
    fig.patch.set_facecolor("white")
    for ax, (fname, title) in zip(axes.flat, picks):
        with Image.open(GEN_DIR / fname) as im:
            ax.imshow(im)
        ax.set_title(title, fontsize=8.8, color="#1e293b", fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(0.8)
    fig.suptitle(
        "Galerie d'images générées par LDM Studio (Stable Diffusion v1.5, 512×512 RGB)",
        fontsize=11.5, fontweight="bold", color="#0b3d66", y=0.98
    )
    plt.subplots_adjust(left=0.02, right=0.98, top=0.89, bottom=0.02, wspace=0.10, hspace=0.28)
    out = FIG_DIR / "generated_gallery_grid.png"
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_variations_and_failure() -> None:
    # 3 puppy variations
    puppies = [
        ("gen_20261224_185913_dba12f.png", "Variation A\n(gen_..._dba12f.png)"),
        ("gen_20261224_193346_8a7dea.png", "Variation B\n(gen_..._8a7dea.png)"),
        ("gen_20261224_193656_9a3c83.png", "Variation C\n(gen_..._9a3c83.png)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), dpi=200)
    fig.patch.set_facecolor("white")
    for ax, (fname, title) in zip(axes, puppies):
        with Image.open(GEN_DIR / fname) as im:
            ax.imshow(im)
        ax.set_title(title, fontsize=8.8, color="#1e293b", pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
    fig.suptitle(
        "Cohérence structurelle inter-générations sur un même cadrage latent (512×512)",
        fontsize=10.5, fontweight="bold", color="#0b3d66", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    out_var = FIG_DIR / "generated_variations.png"
    fig.savefig(out_var, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_var}")

    # Copy astronaut failure mode sample
    with Image.open(GEN_DIR / "gen_20261224_185043_066db7.png") as im:
        out_fail = FIG_DIR / "sd_artifact_astronaut.png"
        im.save(out_fail, format="PNG")
        print(f"Saved {out_fail}")


def make_lora_comparison_with_diff() -> None:
    base_path = LORA_CMP_DIR / "01_base_avant_lora_20261224_192833_932b46.png"
    lora_path = LORA_CMP_DIR / "02_lora_zellige_m2i_r8_20261224_192834_9333a4.png"

    with Image.open(base_path) as b_im, Image.open(lora_path) as l_im:
        b = np.asarray(b_im.convert("RGB"), dtype=np.float32)
        l = np.asarray(l_im.convert("RGB"), dtype=np.float32)

    diff_rgb = np.abs(l - b)
    diff_gray = diff_rgb.mean(axis=2)  # [0, 255]

    mae = float(diff_rgb.mean())
    rmse = float(np.sqrt(np.mean((l - b) ** 2)))
    psnr = 20.0 * math.log10(255.0 / rmse) if rmse > 0 else float("inf")
    mean_shift = (l - b).mean(axis=(0, 1))
    frac_gt_20 = float((diff_gray > 20.0).mean() * 100.0)
    frac_gt_50 = float((diff_gray > 50.0).mean() * 100.0)

    stats = {
        "mae_rgb": round(mae, 2),
        "rmse_rgb": round(rmse, 2),
        "psnr_db": round(psnr, 2),
        "mean_delta_r": round(float(mean_shift[0]), 2),
        "mean_delta_g": round(float(mean_shift[1]), 2),
        "mean_delta_b": round(float(mean_shift[2]), 2),
        "pct_pixels_diff_gt_20": round(frac_gt_20, 2),
        "pct_pixels_diff_gt_50": round(frac_gt_50, 2),
    }
    print("LoRA Avant/Après pixel stats:", json.dumps(stats, indent=2))
    (FIG_DIR / "lora_cmp_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Save 3-panel light-background academic figure
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.1), dpi=220)
    fig.patch.set_facecolor("white")

    axes[0].imshow(b.astype(np.uint8))
    axes[0].set_title("Avant : LDM de base\n(Latence : 0,72 s | LoRA désactivé)", fontsize=9.2, fontweight="bold", color="#0b3d66", pad=6)

    axes[1].imshow(l.astype(np.uint8))
    axes[1].set_title("Après : LDM + zellige_m2i_r8\n(Latence : 0,74 s | lora_scale = 0,85)", fontsize=9.2, fontweight="bold", color="#0b3d66", pad=6)

    hm = axes[2].imshow(diff_gray, cmap="inferno", vmin=0, vmax=140)
    axes[2].set_title(f"Carte de différence |Après − Avant|\n(MAE = {mae:.1f} | PSNR = {psnr:.2f} dB)", fontsize=9.2, fontweight="bold", color="#0b3d66", pad=6)
    cbar = fig.colorbar(hm, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label("Écart moyen RGB (0–255)", fontsize=8, color="#334155")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#94a3b8")
            sp.set_linewidth(0.8)

    fig.suptitle(
        "Comparaison quantitative Avant / Après LoRA (Seed = 42, DPM-Solver++, 512×512)",
        fontsize=11, fontweight="bold", color="#0b3d66", y=0.985
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG_DIR / "lora_avant_apres_clean.png"
    fig.savefig(out, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    crop_ump_logo()
    make_lora_loss_figures()
    make_dataset_grid()
    make_generated_gallery()
    make_variations_and_failure()
    make_lora_comparison_with_diff()
    print("All figures generated successfully.")
