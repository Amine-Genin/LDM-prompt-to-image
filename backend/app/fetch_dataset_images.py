from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

logger = logging.getLogger(__name__)

# Curated Wikimedia Commons public-domain / CC Moroccan zellige & tilework URLs.
# Used when --mode auto or --mode web is selected; any network/HTTP error automatically
# falls back to rich procedural Moroccan zellige mosaics so all 40 images are guaranteed.
WIKIMEDIA_ZELLIGE_URLS: list[tuple[str, str]] = [
    (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3e/Zellij_tilework_in_Meknes.jpg/640px-Zellij_tilework_in_Meknes.jpg",
        "a photo of <sks> moroccan zellige geometric mosaic tilework in Meknes, vibrant cobalt blue and emerald star patterns, architectural detail",
    ),
    (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4e/Zellige_Al-Attarine_Madrasa_Fez.jpg/640px-Zellige_Al-Attarine_Madrasa_Fez.jpg",
        "a photo of <sks> moroccan zellige wall panel at Al-Attarine Madrasa in Fez, intricate carved ceramic star tessellation",
    ),
    (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9f/Fez_Bou_Inania_Madrasa_zellige.jpg/640px-Fez_Bou_Inania_Madrasa_zellige.jpg",
        "a photo of <sks> moroccan zellige courtyard tilework at Bou Inania Madrasa, symmetrical geometric mosaic, natural daylight",
    ),
    (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/2/29/Zellige_Bahia_Palace_Marrakech.jpg/640px-Zellige_Bahia_Palace_Marrakech.jpg",
        "a photo of <sks> moroccan zellige ceramic floor and wall mosaic at Bahia Palace in Marrakech, turquoise and ochre geometry",
    ),
    (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d6/Zellij_Fountain_Fez.jpg/640px-Zellij_Fountain_Fez.jpg",
        "a photo of <sks> moroccan zellige fountain facade in Fez medina, glazed ceramic stars and interlaced ribbons",
    ),
]

# Authentic Moroccan zellige ceramic glaze palettes (Fes, Marrakech, Meknes, Chefchaouen, Rabat)
ZELLIGE_PALETTES: list[dict[str, object]] = [
    {
        "name": "Fes Cobalt & Ivory",
        "desc": "cobalt blue, deep sapphire, ivory white and emerald green ceramic glaze",
        "bg": (244, 241, 232),
        "grout": (214, 208, 194),
        "colors": [(18, 62, 138), (22, 118, 92), (38, 108, 178), (205, 152, 42), (34, 46, 68)],
    },
    {
        "name": "Marrakech Terracotta & Turquoise",
        "desc": "warm terracotta, turquoise teal, saffron ochre and cream ceramic glaze",
        "bg": (245, 236, 224),
        "grout": (210, 195, 178),
        "colors": [(178, 72, 46), (18, 132, 134), (218, 162, 46), (34, 88, 96), (132, 52, 38)],
    },
    {
        "name": "Meknes Emerald & Honey",
        "desc": "emerald green, honey amber, deep obsidian and ivory ceramic glaze",
        "bg": (242, 240, 230),
        "grout": (205, 202, 188),
        "colors": [(16, 110, 74), (204, 146, 36), (32, 42, 48), (44, 144, 110), (146, 86, 32)],
    },
    {
        "name": "Chefchaouen Azure & Mint",
        "desc": "mediterranean azure blue, soft cerulean, mint green and white ceramic glaze",
        "bg": (242, 246, 250),
        "grout": (206, 216, 226),
        "colors": [(26, 98, 172), (56, 148, 206), (36, 152, 138), (18, 64, 122), (188, 154, 72)],
    },
    {
        "name": "Alhambra Andalusian",
        "desc": "ochre gold, royal indigo, olive green and manganese brown ceramic glaze",
        "bg": (246, 240, 226),
        "grout": (212, 200, 180),
        "colors": [(28, 52, 116), (196, 138, 38), (62, 108, 62), (96, 54, 42), (24, 116, 126)],
    },
]

PATTERN_VARIANTS: list[tuple[str, str]] = [
    ("khatam_8", "8-pointed khatam star and cross tessellation"),
    ("rosette_12", "12-pointed radial rosette and hexagonal strapwork"),
    ("octagonal_grid", "interlocking octagonal tiles with diamond inlays"),
    ("medallion_arch", "central geometric star medallion with mosaic border"),
    ("chevron_weave", "diagonal interlaced chevron and lozenge tilework"),
]

LIGHTING_PHRASES: list[str] = [
    "natural courtyard daylight, macro architectural photography",
    "warm golden hour sunlight, crisp ceramic glaze reflections",
    "soft diffused riad lighting, sharp focus, handcrafted detail",
    "overhead studio museum lighting, rich glazed texture",
]


def _center_crop_resize(img: Image.Image, size: int = 512) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = rgb.crop((left, top, left + side, top + side))
    return cropped.resize((size, size), resample=Image.Resampling.BICUBIC)


def _try_download_image(url: str, timeout: float = 6.0, size: int = 512) -> Optional[Image.Image]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "LDM-Master-Academic-Project/1.0 (Educational LoRA Dataset Fetcher)",
            "Accept": "image/*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            raw = resp.read()
        with Image.open(BytesIO(raw)) as img:
            return _center_crop_resize(img, size=size)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, Exception) as exc:
        logger.debug("Download failed for %s: %s", url, exc)
        return None


def _star_polygon(cx: float, cy: float, r_outer: float, r_inner: float, points: int, rot_deg: float = 0.0) -> list[tuple[float, float]]:
    coords: list[tuple[float, float]] = []
    step = math.pi / points
    rot = math.radians(rot_deg)
    for i in range(points * 2):
        r = r_outer if i % 2 == 0 else r_inner
        angle = rot + i * step
        coords.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    return coords


def _regular_polygon(cx: float, cy: float, radius: float, sides: int, rot_deg: float = 0.0) -> list[tuple[float, float]]:
    rot = math.radians(rot_deg)
    return [
        (cx + radius * math.cos(rot + 2 * math.pi * i / sides), cy + radius * math.sin(rot + 2 * math.pi * i / sides))
        for i in range(sides)
    ]


def _apply_ceramic_glaze_finish(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Add subtle handcrafted ceramic glaze variation, micro-grain, and soft directional sheen."""
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape

    # Soft directional daylight gradient across the tile wall
    angle = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = (xx / w) - 0.5
    yy = (yy / h) - 0.5
    grad = (xx * math.cos(angle) + yy * math.sin(angle)) * rng.uniform(14.0, 26.0)

    # Subtle artisanal ceramic surface grain
    grain = rng.normal(0.0, 3.2, size=(h, w, 1)).astype(np.float32)
    arr = np.clip(arr + grad[:, :, None] + grain, 0.0, 255.0).astype(np.uint8)
    out = Image.fromarray(arr, mode="RGB")
    return out.filter(ImageFilter.SMOOTH_MORE).filter(ImageFilter.SHARPEN)


def generate_procedural_zellige(index: int, size: int = 512) -> tuple[Image.Image, str]:
    """
    Generate a high-detail 512x512 RGB procedural Moroccan zellige geometric mosaic
    with deterministic variation across 40+ indices, returning (image, caption).
    """
    rng = np.random.default_rng(1000 + index * 37)
    palette = ZELLIGE_PALETTES[index % len(ZELLIGE_PALETTES)]
    pattern_key, pattern_desc = PATTERN_VARIANTS[(index // len(ZELLIGE_PALETTES)) % len(PATTERN_VARIANTS)]
    lighting_desc = LIGHTING_PHRASES[index % len(LIGHTING_PHRASES)]

    bg = palette["bg"]
    grout = palette["grout"]
    colors = list(palette["colors"])
    # Rotate color order for visual diversity across samples
    shift = (index // 3) % len(colors)
    colors = colors[shift:] + colors[:shift]

    # Supersample at 2x for crisp anti-aliased geometric edges
    ss = size * 2
    canvas = Image.new("RGB", (ss, ss), bg)
    draw = ImageDraw.Draw(canvas)
    grout_w = 5

    if pattern_key == "khatam_8":
        cells = int(rng.choice([3, 4, 5]))
        step = ss / cells
        for row in range(cells + 1):
            for col in range(cells + 1):
                cx, cy = col * step, row * step
                # Outer octagon halo
                oct_pts = _regular_polygon(cx, cy, step * 0.46, 8, rot_deg=22.5)
                draw.polygon(oct_pts, fill=colors[1], outline=grout, width=grout_w)
                # 8-pointed khatam star
                star_pts = _star_polygon(cx, cy, step * 0.36, step * 0.17, 8, rot_deg=0.0)
                draw.polygon(star_pts, fill=colors[0], outline=grout, width=grout_w)
                # Center jewel
                inner_pts = _regular_polygon(cx, cy, step * 0.11, 8, rot_deg=22.5)
                draw.polygon(inner_pts, fill=colors[3], outline=grout, width=grout_w)

        # Interstitial crosses / diamonds at cell centers
        for row in range(cells):
            for col in range(cells):
                mx, my = (col + 0.5) * step, (row + 0.5) * step
                diamond = _star_polygon(mx, my, step * 0.28, step * 0.12, 4, rot_deg=45.0)
                draw.polygon(diamond, fill=colors[2], outline=grout, width=grout_w)
                core = _regular_polygon(mx, my, step * 0.08, 4, rot_deg=0.0)
                draw.polygon(core, fill=colors[4], outline=grout, width=grout_w)

    elif pattern_key == "rosette_12":
        cells = int(rng.choice([2, 3, 4]))
        step = ss / cells
        for row in range(cells + 1):
            for col in range(cells + 1):
                offset = (step * 0.5) if (row % 2 == 1) else 0.0
                cx = col * step + offset - step * 0.25
                cy = row * step * 0.88
                outer_hex = _regular_polygon(cx, cy, step * 0.48, 12, rot_deg=15.0)
                draw.polygon(outer_hex, fill=colors[2], outline=grout, width=grout_w)
                rosette = _star_polygon(cx, cy, step * 0.38, step * 0.20, 12, rot_deg=0.0)
                draw.polygon(rosette, fill=colors[0], outline=grout, width=grout_w)
                petals = _star_polygon(cx, cy, step * 0.20, step * 0.10, 6, rot_deg=30.0)
                draw.polygon(petals, fill=colors[3], outline=grout, width=grout_w)
                center = _regular_polygon(cx, cy, step * 0.08, 6, rot_deg=0.0)
                draw.polygon(center, fill=colors[1], outline=grout, width=grout_w)

    elif pattern_key == "octagonal_grid":
        cells = int(rng.choice([4, 5, 6]))
        step = ss / cells
        for row in range(cells):
            for col in range(cells):
                cx = (col + 0.5) * step
                cy = (row + 0.5) * step
                c_main = colors[(row + col) % 2]
                c_accent = colors[2 + ((row + col) % 2)]
                oct_pts = _regular_polygon(cx, cy, step * 0.48, 8, rot_deg=22.5)
                draw.polygon(oct_pts, fill=c_main, outline=grout, width=grout_w)
                inner_oct = _regular_polygon(cx, cy, step * 0.30, 8, rot_deg=0.0)
                draw.polygon(inner_oct, fill=bg, outline=grout, width=grout_w)
                star = _star_polygon(cx, cy, step * 0.24, step * 0.11, 8, rot_deg=22.5)
                draw.polygon(star, fill=c_accent, outline=grout, width=grout_w)
        # Corner lozenges
        for row in range(cells + 1):
            for col in range(cells + 1):
                lozenge = _regular_polygon(col * step, row * step, step * 0.18, 4, rot_deg=0.0)
                draw.polygon(lozenge, fill=colors[4], outline=grout, width=grout_w)

    elif pattern_key == "medallion_arch":
        # Decorative tiled background grid
        grid_n = 8
        gstep = ss / grid_n
        for r in range(grid_n):
            for c in range(grid_n):
                x0, y0 = c * gstep, r * gstep
                tile_col = colors[1] if (r + c) % 2 == 0 else bg
                draw.rectangle([x0, y0, x0 + gstep, y0 + gstep], fill=tile_col, outline=grout, width=grout_w)
                if (r + c) % 2 == 1:
                    mini = _star_polygon(x0 + gstep / 2, y0 + gstep / 2, gstep * 0.34, gstep * 0.15, 4, rot_deg=45.0)
                    draw.polygon(mini, fill=colors[2], outline=grout, width=3)

        # Frame border
        margin = int(ss * 0.08)
        draw.rectangle([margin, margin, ss - margin, ss - margin], outline=colors[0], width=18)
        draw.rectangle([margin + 22, margin + 22, ss - margin - 22, ss - margin - 22], outline=colors[3], width=8)

        # Central large 16-pointed Moroccan zellige medallion
        cx, cy = ss / 2, ss / 2
        draw.polygon(_regular_polygon(cx, cy, ss * 0.34, 16, rot_deg=11.25), fill=bg, outline=grout, width=grout_w)
        draw.polygon(_star_polygon(cx, cy, ss * 0.31, ss * 0.19, 16, rot_deg=0.0), fill=colors[0], outline=grout, width=grout_w)
        draw.polygon(_star_polygon(cx, cy, ss * 0.20, ss * 0.11, 8, rot_deg=22.5), fill=colors[3], outline=grout, width=grout_w)
        draw.polygon(_star_polygon(cx, cy, ss * 0.11, ss * 0.05, 8, rot_deg=0.0), fill=colors[1], outline=grout, width=grout_w)

    else:  # chevron_weave
        stripes = int(rng.choice([6, 8, 10]))
        step = ss / stripes
        for r in range(-1, stripes + 2):
            for c in range(-1, stripes + 2):
                cx = c * step + (step * 0.5 if r % 2 else 0.0)
                cy = r * step
                loz = [
                    (cx, cy - step * 0.5),
                    (cx + step * 0.5, cy),
                    (cx, cy + step * 0.5),
                    (cx - step * 0.5, cy),
                ]
                draw.polygon(loz, fill=colors[(r + c) % len(colors)], outline=grout, width=grout_w)
                inner = [
                    (cx, cy - step * 0.26),
                    (cx + step * 0.26, cy),
                    (cx, cy + step * 0.26),
                    (cx - step * 0.26, cy),
                ]
                draw.polygon(inner, fill=bg if (r % 2 == 0) else colors[(r + c + 2) % len(colors)], outline=grout, width=4)

    img = canvas.resize((size, size), resample=Image.Resampling.LANCZOS)
    img = _apply_ceramic_glaze_finish(img, rng)

    caption = (
        f"a photo of <sks> moroccan zellige geometric mosaic tilework, {pattern_desc}, "
        f"{palette['desc']}, {lighting_desc}"
    )
    return img, caption


def _try_generate_synthetic_sd(
    count: int,
    dataset_dir: Path,
    resolution: int,
    seed: int,
) -> list[dict[str, str]]:
    """Optional GPU-accelerated synthetic domain generation via LDMEngine."""
    import torch
    from app.ldm_engine import LDMEngine

    if not torch.cuda.is_available():
        logger.warning("CUDA indisponible pour --mode synthetic ; bascule automatique sur motifs procéduraux.")
        return []

    engine = LDMEngine()
    entries: list[dict[str, str]] = []
    for idx in range(count):
        palette = ZELLIGE_PALETTES[idx % len(ZELLIGE_PALETTES)]
        _, pattern_desc = PATTERN_VARIANTS[(idx // len(ZELLIGE_PALETTES)) % len(PATTERN_VARIANTS)]
        lighting = LIGHTING_PHRASES[idx % len(LIGHTING_PHRASES)]
        caption = (
            f"a photo of <sks> moroccan zellige geometric mosaic tilework, {pattern_desc}, "
            f"{palette['desc']}, {lighting}"
        )
        file_name = f"img{idx + 1:02d}.png"
        img, _ = engine.generate_image(
            prompt=caption.replace("<sks> ", ""),
            negative_prompt="blurry, low quality, text, watermark, distorted, people",
            scheduler="DPM-Solver++",
            num_inference_steps=25,
            guidance_scale=7.5,
            width=resolution,
            height=resolution,
            seed=seed + idx,
            save_dir=dataset_dir,
            filename_prefix=f"tmp_{idx + 1:02d}",
        )
        final_path = dataset_dir / file_name
        img.convert("RGB").resize((resolution, resolution), Image.Resampling.BICUBIC).save(final_path)
        # Clean temporary file created by generate_image
        for tmp_file in dataset_dir.glob(f"tmp_{idx + 1:02d}_*.png"):
            tmp_file.unlink(missing_ok=True)
        entries.append({"file_name": file_name, "text": caption})
    return entries


def populate_zellige_dataset(
    *,
    dataset_dir: Path,
    num_images: int = 40,
    resolution: int = 512,
    mode: str = "auto",
    seed: int = 42,
) -> Path:
    """
    Populate `dataset_dir` with `num_images` valid 512x512 RGB images (img01.png .. img40.png)
    and generate an aligned `metadata.jsonl`, then validate every image.
    """
    target_dir = dataset_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    metadata_entries: list[dict[str, str]] = []

    if mode == "synthetic":
        metadata_entries = _try_generate_synthetic_sd(num_images, target_dir, resolution, seed)

    if not metadata_entries:
        web_downloaded = 0
        for idx in range(num_images):
            file_name = f"img{idx + 1:02d}.png"
            out_path = target_dir / file_name
            img: Optional[Image.Image] = None
            caption = ""

            if mode in ("auto", "web") and idx < len(WIKIMEDIA_ZELLIGE_URLS):
                url, web_caption = WIKIMEDIA_ZELLIGE_URLS[idx]
                img = _try_download_image(url, timeout=5.0, size=resolution)
                if img is not None:
                    caption = web_caption
                    web_downloaded += 1

            if img is None:
                img, caption = generate_procedural_zellige(index=idx, size=resolution)

            img.convert("RGB").save(out_path, format="PNG")
            metadata_entries.append({"file_name": file_name, "text": caption})

        logger.info(
            "Dataset peuplé dans %s : %d images générées (%d téléchargées, %d motifs zellige procéduraux).",
            target_dir,
            len(metadata_entries),
            web_downloaded,
            len(metadata_entries) - web_downloaded,
        )

    metadata_path = target_dir / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as handle:
        for entry in metadata_entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # Automatic verification & alignment check
    verify_dataset_integrity(target_dir, expected_count=num_images, expected_resolution=resolution)
    return target_dir


def verify_dataset_integrity(dataset_dir: Path, expected_count: int = 40, expected_resolution: int = 512) -> None:
    """Verify every metadata.jsonl entry maps to a readable RGB 512x512 PNG."""
    metadata_path = dataset_dir / "metadata.jsonl"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.jsonl manquant dans {dataset_dir}")

    entries = [json.loads(line) for line in metadata_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(entries) != expected_count:
        raise ValueError(f"Nombre d'entrées metadata.jsonl ({len(entries)}) != attendu ({expected_count}).")

    for entry in entries:
        img_path = dataset_dir / entry["file_name"]
        if not img_path.exists():
            raise FileNotFoundError(f"Image manquante : {img_path}")
        with Image.open(img_path) as img:
            if img.mode != "RGB" or img.size != (expected_resolution, expected_resolution):
                raise ValueError(
                    f"{img_path.name} invalide : mode={img.mode}, size={img.size} "
                    f"(attendu RGB {expected_resolution}x{expected_resolution})"
                )

    logger.info(
        "Vérification OK : %d images RGB %dx%d alignées avec %s.",
        len(entries),
        expected_resolution,
        expected_resolution,
        metadata_path.name,
    )


def _parse_args() -> argparse.Namespace:
    default_dir = Path(__file__).resolve().parent.parent / "datasets" / "zellige_m2i"
    parser = argparse.ArgumentParser(
        description="Peuple automatiquement backend/datasets/zellige_m2i/ avec 40 images 512x512 RGB + metadata.jsonl."
    )
    parser.add_argument("--output_dir", type=str, default=str(default_dir), help="Dossier cible du dataset LoRA")
    parser.add_argument("--num_images", type=int, default=40, help="Nombre d'images à générer/récupérer (défaut: 40)")
    parser.add_argument("--resolution", type=int, default=512, help="Résolution carrée en pixels (défaut: 512)")
    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "procedural", "web", "synthetic"],
        help="auto (web + fallback procédural), procedural (100%% hors-ligne), synthetic (génération LDM GPU)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed pour la reproductibilité")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = _parse_args()
    try:
        populate_zellige_dataset(
            dataset_dir=Path(args.output_dir),
            num_images=args.num_images,
            resolution=args.resolution,
            mode=args.mode,
            seed=args.seed,
        )
    except Exception as exc:
        logger.error("Échec de la préparation du dataset : %s", exc)
        sys.exit(1)
