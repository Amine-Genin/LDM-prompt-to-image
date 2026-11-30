#!/usr/bin/env python3
"""
Script de vérification du dataset LoRA (images 512x512 + metadata.jsonl).
Usage :
    python backend/datasets/sample_domain/verify_dataset.py --dataset_dir backend/datasets/sample_domain
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image


def verify_dataset(dataset_dir: Path, expected_min_images: int = 10) -> int:
    root = dataset_dir.resolve()
    metadata_path = root / "metadata.jsonl"

    print(f"Vérification du dataset LoRA : {root}")
    if not metadata_path.exists():
        print(f"[ERREUR] Fichier introuvable : {metadata_path}")
        return 1

    valid_count = 0
    errors: list[str] = []
    warnings: list[str] = []

    with metadata_path.open("r", encoding="utf-8") as handle:
        for line_num, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"Ligne {line_num}: JSON invalide ({exc})")
                continue

            file_name = entry.get("file_name")
            caption = entry.get("text")
            if not file_name or not caption:
                errors.append(f"Ligne {line_num}: clés 'file_name' et 'text' obligatoires.")
                continue

            img_path = root / file_name
            if not img_path.exists():
                errors.append(f"Ligne {line_num}: image manquante -> {img_path.name}")
                continue

            try:
                with Image.open(img_path) as img:
                    img.verify()
                with Image.open(img_path) as img:
                    w, h = img.size
                    if w < 512 or h < 512:
                        warnings.append(f"{file_name}: résolution {w}x{h} inférieure à 512x512 (upscaling requis).")
                    elif w != 512 or h != 512:
                        warnings.append(f"{file_name}: résolution {w}x{h} (sera recadrée en 512x512).")
                valid_count += 1
            except Exception as exc:
                errors.append(f"Ligne {line_num}: image corrompue ({file_name}) -> {exc}")

    print(f"Images valides trouvées : {valid_count}")
    if valid_count < expected_min_images:
        warnings.append(
            f"Seulement {valid_count} images valides (recommandé : 30 à 50 images pour un fine-tuning LoRA stable)."
        )

    for warn in warnings:
        print(f"[AVERTISSEMENT] {warn}")
    for err in errors:
        print(f"[ERREUR] {err}")

    if errors:
        print("Statut : ÉCHEC — corrigez les erreurs avant de lancer lora_trainer.py.")
        return 1

    print("Statut : OK — dataset prêt pour l'entraînement LoRA.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Valide un dataset LoRA (images + metadata.jsonl).")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=str(Path(__file__).resolve().parent),
        help="Chemin du dossier dataset contenant metadata.jsonl et les images.",
    )
    args = parser.parse_args()
    sys.exit(verify_dataset(Path(args.dataset_dir)))
