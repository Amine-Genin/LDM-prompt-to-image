from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPTextModel, CLIPTokenizer

logger = logging.getLogger(__name__)


class DomainImageTextDataset(Dataset):
    """
    Lightweight dataset reading a folder of domain images + metadata.jsonl.
    Expected metadata.jsonl format (one JSON object per line):
        {"file_name": "img01.png", "text": "a photo of <sks> ..."}
    """

    def __init__(
        self,
        dataset_dir: Path,
        tokenizer: CLIPTokenizer,
        resolution: int = 512,
        center_crop: bool = True,
    ) -> None:
        self.dataset_dir = Path(dataset_dir).resolve()
        self.tokenizer = tokenizer
        self.resolution = resolution
        self.center_crop = center_crop

        metadata_path = self.dataset_dir / "metadata.jsonl"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Fichier metadata.jsonl introuvable dans {self.dataset_dir}. "
                "Format attendu : une ligne JSON par image avec 'file_name' et 'text'."
            )

        self.samples: list[tuple[Path, str]] = []
        with metadata_path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                file_name = entry.get("file_name")
                caption = entry.get("text")
                if not file_name or not caption:
                    raise ValueError(f"Ligne {line_num} invalide dans metadata.jsonl : 'file_name' et 'text' requis.")
                img_path = self.dataset_dir / file_name
                if not img_path.exists():
                    raise FileNotFoundError(f"Image référencée introuvable : {img_path}")
                self.samples.append((img_path, str(caption)))

        if len(self.samples) == 0:
            raise ValueError(f"Aucun échantillon valide trouvé dans {metadata_path}.")

    def __len__(self) -> int:
        return len(self.samples)

    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        img = image.convert("RGB")
        if self.center_crop:
            w, h = img.size
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            img = img.crop((left, top, left + side, top + side))
        img = img.resize((self.resolution, self.resolution), resample=Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
        return torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        img_path, caption = self.samples[idx]
        with Image.open(img_path) as img:
            pixel_values = self._preprocess_image(img)

        input_ids = self.tokenizer(
            caption,
            truncation=True,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids[0]

        return {"pixel_values": pixel_values, "input_ids": input_ids}


def _render_loss_curve(history: list[dict[str, float]], metadata: dict[str, Any], output_path: Path) -> None:
    if not history:
        return

    steps = [pt["step"] for pt in history]
    raw_losses = [pt["loss"] for pt in history]
    smooth_losses = [pt["smoothed_loss"] for pt in history]

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#020617")

    ax.plot(steps, raw_losses, color="#38bdf8", alpha=0.32, linewidth=1.2, label="Loss brute (MSE latent)")
    ax.plot(steps, smooth_losses, color="#818cf8", linewidth=2.2, label="Moyenne mobile (EMA)")

    ax.set_title(
        f"Convergence du Fine-Tuning LoRA — {metadata['lora_name']} (r={metadata['rank']}, α={metadata['lora_alpha']})",
        color="#f8fafc",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Étapes d'optimisation (Steps)", color="#cbd5e1", fontsize=10)
    ax.set_ylabel("Loss MSE (Espace Latent)", color="#cbd5e1", fontsize=10)
    ax.tick_params(colors="#94a3b8", labelsize=9)
    ax.grid(color="#1e293b", linestyle="--", linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    legend = ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=9)
    legend.get_frame().set_alpha(0.9)

    plt.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def train_lora(
    *,
    dataset_dir: Path,
    output_dir: Path,
    model_id: str = "runwayml/stable-diffusion-v1-5",
    max_train_steps: int = 500,
    rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    learning_rate: float = 1e-4,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 4,
    resolution: int = 512,
    mixed_precision: str = "fp16",
    seed: int = 42,
    hf_token: Optional[str] = None,
) -> dict[str, Any]:
    """
    Fine-tune Stable Diffusion U-Net cross/self-attention projections (to_q, to_k, to_v, to_out.0)
    using PEFT LoRA in latent space, optimized for NVIDIA RTX GPUs (fp16 + gradient accumulation).
    """
    dataset_path = Path(dataset_dir).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    lora_name = out_path.name

    cuda_available = torch.cuda.is_available()
    effective_mixed_precision = mixed_precision if cuda_available else "no"
    weight_dtype = torch.float16 if effective_mixed_precision == "fp16" else torch.float32

    torch.manual_seed(seed)
    if cuda_available:
        torch.cuda.manual_seed_all(seed)

    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        mixed_precision=effective_mixed_precision,
    )

    auth_kwargs: dict[str, Any] = {"token": hf_token} if hf_token else {}

    logger.info("Loading base LDM components from '%s'...", model_id)
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer", **auth_kwargs)
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler", **auth_kwargs)
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", **auth_kwargs)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", **auth_kwargs)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", **auth_kwargs)

    # Freeze base parameters (VAE, CLIP, U-Net base weights)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    # Inject LoRA adapters into U-Net attention layers
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_config)
    trainable_params = [p for p in unet.parameters() if p.requires_grad]
    num_trainable = sum(p.numel() for p in trainable_params)
    num_total = sum(p.numel() for p in unet.parameters())
    logger.info(
        "LoRA injected (r=%d, alpha=%d): %d trainable params / %d total (%.3f%%)",
        rank,
        lora_alpha,
        num_trainable,
        num_total,
        100.0 * num_trainable / max(num_total, 1),
    )

    dataset = DomainImageTextDataset(dataset_dir=dataset_path, tokenizer=tokenizer, resolution=resolution)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, betas=(0.9, 0.999), weight_decay=1e-2)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(max_train_steps, 1), eta_min=learning_rate * 0.1
    )

    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(unet, optimizer, dataloader, lr_scheduler)

    num_update_steps_per_epoch = max(math.ceil(len(dataloader) / gradient_accumulation_steps), 1)
    num_epochs = math.ceil(max_train_steps / num_update_steps_per_epoch)

    history: list[dict[str, float]] = []
    ema_loss: Optional[float] = None
    global_step = 0
    start_time = time.perf_counter()

    unet.train()
    for _epoch in range(num_epochs):
        for batch in dataloader:
            with accelerator.accumulate(unet):
                pixel_values = batch["pixel_values"].to(device=accelerator.device, dtype=weight_dtype)
                input_ids = batch["input_ids"].to(device=accelerator.device)

                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor
                    encoder_hidden_states = text_encoder(input_ids)[0]

                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
                target = noise if noise_scheduler.config.prediction_type == "epsilon" else noise_scheduler.get_velocity(
                    latents, noise, timesteps
                )

                loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                loss_val = float(loss.detach().item())
                ema_loss = loss_val if ema_loss is None else 0.9 * ema_loss + 0.1 * loss_val
                current_lr = float(lr_scheduler.get_last_lr()[0])

                history.append(
                    {
                        "step": global_step,
                        "loss": round(loss_val, 6),
                        "smoothed_loss": round(ema_loss, 6),
                        "lr": round(current_lr, 8),
                    }
                )

                if global_step == 1 or global_step % 25 == 0 or global_step == max_train_steps:
                    logger.info(
                        "Step %d/%d | loss=%.4f | ema_loss=%.4f | lr=%.2e",
                        global_step,
                        max_train_steps,
                        loss_val,
                        ema_loss,
                        current_lr,
                    )

                if global_step >= max_train_steps:
                    break
        if global_step >= max_train_steps:
            break

    elapsed_sec = round(time.perf_counter() - start_time, 2)

    # Save LoRA adapter weights in diffusers-compatible safetensors format
    unwrapped_unet = accelerator.unwrap_model(unet)
    peft_state_dict = get_peft_model_state_dict(unwrapped_unet)
    peft_state_dict = {
        key.removeprefix("base_model.model."): value for key, value in peft_state_dict.items()
    }
    unet_lora_state_dict = convert_state_dict_to_diffusers(peft_state_dict)
    StableDiffusionPipeline.save_lora_weights(
        save_directory=str(out_path),
        unet_lora_layers=unet_lora_state_dict,
        safe_serialization=True,
    )

    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    losses_only = [pt["loss"] for pt in history]

    metrics_payload: dict[str, Any] = {
        "lora_name": lora_name,
        "model_id": model_id,
        "dataset_dir": str(dataset_path),
        "num_images": len(dataset),
        "rank": rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": ["to_q", "to_k", "to_v", "to_out.0"],
        "trainable_params": num_trainable,
        "max_train_steps": max_train_steps,
        "completed_steps": global_step,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "resolution": resolution,
        "mixed_precision": effective_mixed_precision,
        "seed": seed,
        "device": "cuda" if cuda_available else "cpu",
        "gpu_name": gpu_name,
        "training_time_sec": elapsed_sec,
        "final_loss": round(losses_only[-1], 6) if losses_only else 0.0,
        "min_loss": round(min(losses_only), 6) if losses_only else 0.0,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "loss_curve_url": f"/lora_weights/{lora_name}/training_loss_curve.png",
        "history": history,
    }

    curve_path = out_path / "training_loss_curve.png"
    _render_loss_curve(history, metrics_payload, curve_path)

    metrics_path = out_path / "training_loss.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    logger.info("LoRA weights saved to %s (training time: %.2fs)", out_path, elapsed_sec)
    return metrics_payload


def _parse_args() -> argparse.Namespace:
    default_weights_root = Path(__file__).resolve().parent.parent / "lora_weights"
    default_dataset = Path(__file__).resolve().parent.parent / "datasets" / "sample_domain"

    parser = argparse.ArgumentParser(
        description="Fine-tuning LoRA (PEFT + Diffusers) pour Latent Diffusion Models."
    )
    parser.add_argument("--dataset_dir", type=str, default=str(default_dataset), help="Dossier images + metadata.jsonl")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(default_weights_root / "domain_lora_r8"),
        help="Dossier de sauvegarde des poids .safetensors et training_loss.json",
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default=os.getenv("LDM_MODEL_ID", "runwayml/stable-diffusion-v1-5"),
        help="Identifiant Hugging Face du modèle de base",
    )
    parser.add_argument("--steps", type=int, default=500, help="Nombre d'étapes d'optimisation")
    parser.add_argument("--rank", type=int, default=8, choices=[4, 8, 16], help="Rang LoRA (r=4 ou r=8 recommandé)")
    parser.add_argument("--lora_alpha", type=int, default=16, help="Facteur d'échelle LoRA alpha")
    parser.add_argument("--lr", type=float, default=1e-4, help="Taux d'apprentissage AdamW")
    parser.add_argument("--batch_size", type=int, default=1, help="Taille de batch par GPU")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--resolution", type=int, default=512, help="Résolution carrée d'entraînement (512)")
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = _parse_args()
    train_lora(
        dataset_dir=Path(args.dataset_dir),
        output_dir=Path(args.output_dir),
        model_id=args.model_id,
        max_train_steps=args.steps,
        rank=args.rank,
        lora_alpha=args.lora_alpha,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        resolution=args.resolution,
        mixed_precision=args.mixed_precision,
        seed=args.seed,
        hf_token=os.getenv("HF_TOKEN") or None,
    )
