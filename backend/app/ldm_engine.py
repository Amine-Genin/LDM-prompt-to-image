from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerDiscreteScheduler,
    PNDMScheduler,
    StableDiffusionPipeline,
)
from PIL import Image

from app.schemas import (
    GenerateResponse,
    LatentEvolutionResponse,
    LatentStepSnapshot,
    SchedulerInfo,
    SchedulerName,
)

logger = logging.getLogger(__name__)

# Standard linear projection from Stable Diffusion v1.x 4-channel latent space to RGB.
# Allows visual inspection of z_t directly in latent space (H/8 x W/8) prior to VAE decoding.
SD1_LATENT_RGB_FACTORS = np.array(
    [
        [0.298, 0.207, 0.208],
        [0.187, 0.286, 0.173],
        [-0.158, 0.189, 0.264],
        [-0.184, -0.271, -0.473],
    ],
    dtype=np.float32,
)

SCHEDULER_REGISTRY: dict[SchedulerName, dict[str, Any]] = {
    "DDIM": {
        "name": "DDIM (Denoising Diffusion Implicit Models)",
        "class": DDIMScheduler,
        "kwargs": {},
        "description": "Échantillonneur déterministe non-Markovien (Song et al., 2021), référence de l'article LDM.",
        "recommended_steps": 30,
    },
    "Euler": {
        "name": "Euler Discrete",
        "class": EulerDiscreteScheduler,
        "kwargs": {},
        "description": "Intégrateur ODE d'Euler d'ordre 1, rapide et net sur des trajectoires courtes.",
        "recommended_steps": 30,
    },
    "DPM-Solver++": {
        "name": "DPM-Solver++ (2M)",
        "class": DPMSolverMultistepScheduler,
        "kwargs": {"algorithm_type": "dpmsolver++", "solver_order": 2},
        "description": "Solveur ODE multi-étapes haute précision convergeant en 20-30 itérations.",
        "recommended_steps": 25,
    },
    "PNDM": {
        "name": "PNDM (Pseudo Numerical Methods)",
        "class": PNDMScheduler,
        "kwargs": {},
        "description": "Méthode pseudo-numérique (Runge-Kutta / linéaire multi-étapes), scheduler historique SD v1.x.",
        "recommended_steps": 35,
    },
}


class LDMEngine:
    """
    Latent Diffusion Model inference engine implementing Rombach et al. (CVPR 2022).

    Features:
    - Lazy pipeline loading so UI/experiments browsing works without a GPU.
    - Automatic CUDA float16 execution with transparent CPU float32 fallback.
    - Dynamic scheduler switching without reloading UNet/VAE/CLIP weights.
    - Intermediate latent tensor (z_t) capture and VAE decoding for space analysis.
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        outputs_dir: Optional[Path] = None,
        force_device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id or os.getenv("LDM_MODEL_ID", "runwayml/stable-diffusion-v1-5")
        self.hf_token = os.getenv("HF_TOKEN") or None
        default_outputs = Path(__file__).resolve().parent.parent / "outputs"
        self.outputs_dir = Path(outputs_dir or os.getenv("OUTPUTS_DIR", str(default_outputs))).resolve()
        self.generated_dir = self.outputs_dir / "generated"
        self.latent_dir = self.outputs_dir / "latent"
        self.experiments_dir = self.outputs_dir / "experiments"

        for directory in (self.outputs_dir, self.generated_dir, self.latent_dir, self.experiments_dir):
            directory.mkdir(parents=True, exist_ok=True)

        requested_device = (force_device or os.getenv("LDM_DEVICE", "auto")).lower()
        if requested_device == "cpu":
            self.device = "cpu"
        elif requested_device == "cuda":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._pipe: Optional[StableDiffusionPipeline] = None
        self._base_scheduler_config: Optional[dict[str, Any]] = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    @property
    def cuda_available(self) -> bool:
        return torch.cuda.is_available()

    @property
    def gpu_name(self) -> Optional[str]:
        if torch.cuda.is_available():
            try:
                return torch.cuda.get_device_name(0)
            except Exception:
                return "CUDA GPU"
        return None

    def get_schedulers_info(self) -> list[SchedulerInfo]:
        return [
            SchedulerInfo(
                id=key,
                name=meta["name"],
                class_name=meta["class"].__name__,
                description=meta["description"],
                recommended_steps=meta["recommended_steps"],
            )
            for key, meta in SCHEDULER_REGISTRY.items()
        ]

    def ensure_loaded(self) -> StableDiffusionPipeline:
        """Load the pretrained Stable Diffusion pipeline lazily."""
        if self._pipe is not None:
            return self._pipe

        logger.info("Loading LDM pipeline '%s' on %s (%s)...", self.model_id, self.device, self.dtype)
        load_kwargs: dict[str, Any] = {
            "torch_dtype": self.dtype,
            "safety_checker": None,
            "requires_safety_checker": False,
        }
        if self.hf_token:
            load_kwargs["token"] = self.hf_token
        if self.device == "cuda":
            load_kwargs["variant"] = "fp16"

        try:
            pipe = StableDiffusionPipeline.from_pretrained(self.model_id, **load_kwargs)
        except Exception as exc:
            # Some checkpoints (e.g., CompVis/stable-diffusion-v1-4) do not publish an explicit fp16 variant tag
            if "variant" in load_kwargs:
                logger.warning("fp16 variant not found for %s (%s); retrying default weights in %s.", self.model_id, exc, self.dtype)
                load_kwargs.pop("variant", None)
                pipe = StableDiffusionPipeline.from_pretrained(self.model_id, **load_kwargs)
            else:
                raise

        pipe = pipe.to(self.device)
        if self.device == "cuda":
            pipe.enable_attention_slicing()
            try:
                pipe.enable_vae_slicing()
            except Exception:
                pass
            torch.backends.cuda.matmul.allow_tf32 = True

        self._base_scheduler_config = dict(pipe.scheduler.config)
        self._pipe = pipe
        logger.info("LDM pipeline loaded successfully.")
        return self._pipe

    def _set_scheduler(self, pipe: StableDiffusionPipeline, scheduler_name: SchedulerName) -> None:
        if scheduler_name not in SCHEDULER_REGISTRY:
            raise ValueError(f"Unsupported scheduler '{scheduler_name}'. Supported: {list(SCHEDULER_REGISTRY.keys())}")
        meta = SCHEDULER_REGISTRY[scheduler_name]
        scheduler_cls = meta["class"]
        config = dict(self._base_scheduler_config or pipe.scheduler.config)
        pipe.scheduler = scheduler_cls.from_config(config, **meta["kwargs"])

    def _make_generator(self, seed: int) -> torch.Generator:
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        return generator

    def _reset_vram_stats(self) -> None:
        if self.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

    def _read_vram_stats(self) -> tuple[float, float]:
        if self.device == "cuda":
            torch.cuda.synchronize()
            allocated_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            return round(allocated_mb, 2), round(peak_mb, 2)
        return 0.0, 0.0

    def to_output_url(self, file_path: Path) -> str:
        rel = file_path.resolve().relative_to(self.outputs_dir).as_posix()
        return f"/outputs/{rel}"

    @staticmethod
    def latent_to_rgb_image(latent: torch.Tensor, upscale_size: tuple[int, int] = (256, 256)) -> Image.Image:
        """
        Project a 4-channel latent tensor z_t (1, 4, H/8, W/8) into a visual RGB image
        using the SD v1.x linear latent-to-RGB matrix, then nearest-neighbor upscale
        so the spatial latent grid structure remains visible.
        """
        lat = latent[0].detach().float().cpu().numpy()  # (4, h, w)
        rgb = np.einsum("chw,cd->hwd", lat, SD1_LATENT_RGB_FACTORS)
        # Robust min-max normalization per frame for clear contrast
        low, high = np.percentile(rgb, 2), np.percentile(rgb, 98)
        if high - low < 1e-5:
            rgb_norm = np.clip((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-5), 0.0, 1.0)
        else:
            rgb_norm = np.clip((rgb - low) / (high - low), 0.0, 1.0)
        rgb_uint8 = (rgb_norm * 255.0).astype(np.uint8)
        img = Image.fromarray(rgb_uint8, mode="RGB")
        return img.resize(upscale_size, resample=Image.Resampling.NEAREST)

    def _decode_latent_to_image(self, pipe: StableDiffusionPipeline, latent: torch.Tensor) -> Image.Image:
        """Decode an intermediate latent z_t into pixel space using the VAE decoder D(z_t)."""
        with torch.no_grad():
            scaled_latent = latent.to(device=self.device, dtype=pipe.vae.dtype) / pipe.vae.config.scaling_factor
            decoded = pipe.vae.decode(scaled_latent, return_dict=False)[0]
            image = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
            image_np = image[0].detach().float().cpu().permute(1, 2, 0).numpy()
            image_uint8 = (image_np * 255.0).round().astype(np.uint8)
            return Image.fromarray(image_uint8, mode="RGB")

    def generate_image(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        scheduler: SchedulerName,
        num_inference_steps: int,
        guidance_scale: float,
        width: int,
        height: int,
        seed: Optional[int],
        save_dir: Optional[Path] = None,
        filename_prefix: str = "gen",
    ) -> tuple[Image.Image, GenerateResponse]:
        effective_seed = int(seed) if seed is not None else int(torch.randint(0, 2_147_483_647, (1,)).item())
        target_dir = save_dir or self.generated_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            pipe = self.ensure_loaded()
            self._set_scheduler(pipe, scheduler)
            generator = self._make_generator(effective_seed)
            self._reset_vram_stats()

            start = time.perf_counter()
            with torch.inference_mode():
                result = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt or None,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    width=width,
                    height=height,
                    generator=generator,
                )
            if self.device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            vram_allocated, vram_peak = self._read_vram_stats()

        image: Image.Image = result.images[0]
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        short_id = uuid.uuid4().hex[:6]
        filename = f"{filename_prefix}_{timestamp}_{short_id}.png"
        output_path = target_dir / filename
        image.save(output_path)

        response = GenerateResponse(
            image_url=self.to_output_url(output_path),
            filename=filename,
            prompt=prompt,
            negative_prompt=negative_prompt,
            scheduler=scheduler,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            seed=effective_seed,
            inference_time_sec=round(elapsed, 3),
            time_per_step_sec=round(elapsed / max(num_inference_steps, 1), 4),
            vram_allocated_mb=vram_allocated,
            vram_peak_mb=vram_peak,
            device=self.device,
            model_id=self.model_id,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        return image, response

    def capture_latent_evolution(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        scheduler: SchedulerName,
        num_inference_steps: int,
        guidance_scale: float,
        width: int,
        height: int,
        seed: int,
        num_snapshots: int = 6,
        save_dir: Optional[Path] = None,
        run_id: Optional[str] = None,
    ) -> LatentEvolutionResponse:
        """
        Execute diffusion while capturing intermediate latent tensors z_t at evenly spaced
        denoising steps, then render both z_t (latent space) and D(z_t) (decoded pixel space)
        into individual frames and a publication-ready Matplotlib comparison grid.
        """
        effective_run_id = run_id or f"latent_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        target_dir = (save_dir or (self.latent_dir / effective_run_id)).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        # Indices (0-based step index) to capture, always including step 0 and final step
        capture_indices = sorted(
            set(np.linspace(0, num_inference_steps - 1, num=min(num_snapshots, num_inference_steps)).round().astype(int).tolist())
        )
        captured_tensors: list[tuple[int, int, torch.Tensor]] = []

        def on_step_end(pipe_ref: StableDiffusionPipeline, step_index: int, timestep: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
            if step_index in capture_indices:
                latents = callback_kwargs["latents"].detach().cpu().clone()
                ts_val = int(timestep.item()) if hasattr(timestep, "item") else int(timestep)
                captured_tensors.append((step_index + 1, ts_val, latents))
            return callback_kwargs

        with self._lock:
            pipe = self.ensure_loaded()
            self._set_scheduler(pipe, scheduler)
            generator = self._make_generator(seed)
            self._reset_vram_stats()

            start = time.perf_counter()
            with torch.inference_mode():
                result = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt or None,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    width=width,
                    height=height,
                    generator=generator,
                    callback_on_step_end=on_step_end,
                    callback_on_step_end_tensor_inputs=["latents"],
                )
            if self.device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            _, vram_peak = self._read_vram_stats()

            final_image: Image.Image = result.images[0]
            final_path = target_dir / "final_decoded.png"
            final_image.save(final_path)

            snapshots: list[LatentStepSnapshot] = []
            latent_pil_frames: list[Image.Image] = []
            decoded_pil_frames: list[Image.Image] = []

            for step_num, ts_val, lat_tensor in captured_tensors:
                lat_img = self.latent_to_rgb_image(lat_tensor, upscale_size=(width // 2, height // 2))
                dec_img = self._decode_latent_to_image(pipe, lat_tensor)

                lat_file = target_dir / f"step_{step_num:03d}_latent.png"
                dec_file = target_dir / f"step_{step_num:03d}_decoded.png"
                lat_img.save(lat_file)
                dec_img.save(dec_file)

                latent_pil_frames.append(lat_img)
                decoded_pil_frames.append(dec_img)

                snapshots.append(
                    LatentStepSnapshot(
                        step=step_num,
                        timestep=ts_val,
                        latent_shape=list(lat_tensor.shape),
                        latent_mean=round(float(lat_tensor.float().mean().item()), 4),
                        latent_std=round(float(lat_tensor.float().std().item()), 4),
                        latent_image_url=self.to_output_url(lat_file),
                        decoded_image_url=self.to_output_url(dec_file),
                    )
                )

        grid_path = target_dir / "latent_evolution_grid.png"
        self._render_latent_grid(
            snapshots=snapshots,
            latent_images=latent_pil_frames,
            decoded_images=decoded_pil_frames,
            scheduler=scheduler,
            seed=seed,
            output_path=grid_path,
        )

        return LatentEvolutionResponse(
            run_id=effective_run_id,
            prompt=prompt,
            scheduler=scheduler,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            seed=seed,
            inference_time_sec=round(elapsed, 3),
            vram_peak_mb=vram_peak,
            grid_image_url=self.to_output_url(grid_path),
            final_image_url=self.to_output_url(final_path),
            snapshots=snapshots,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def _render_latent_grid(
        *,
        snapshots: list[LatentStepSnapshot],
        latent_images: list[Image.Image],
        decoded_images: list[Image.Image],
        scheduler: str,
        seed: int,
        output_path: Path,
    ) -> None:
        n_cols = len(snapshots)
        if n_cols == 0:
            return

        fig, axes = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 6.8), dpi=160)
        fig.patch.set_facecolor("#0f172a")
        if n_cols == 1:
            axes = np.array([[axes[0]], [axes[1]]])

        for col, (snap, lat_img, dec_img) in enumerate(zip(snapshots, latent_images, decoded_images)):
            ax_top = axes[0, col]
            ax_top.imshow(lat_img)
            ax_top.set_title(
                f"Step {snap.step} (t={snap.timestep})\nσ={snap.latent_std:.2f}",
                color="#e2e8f0",
                fontsize=9.5,
                pad=6,
            )
            ax_top.set_xticks([])
            ax_top.set_yticks([])
            for spine in ax_top.spines.values():
                spine.set_edgecolor("#334155")

            ax_bot = axes[1, col]
            ax_bot.imshow(dec_img)
            ax_bot.set_xticks([])
            ax_bot.set_yticks([])
            for spine in ax_bot.spines.values():
                spine.set_edgecolor("#334155")

            if col == 0:
                ax_top.set_ylabel("Espace Latent z_t\n(4 × H/8 × W/8)", color="#94a3b8", fontsize=10, fontweight="bold")
                ax_bot.set_ylabel("Décodage VAE D(z_t)\n(Espace Pixels)", color="#38bdf8", fontsize=10, fontweight="bold")

        fig.suptitle(
            f"Évolution du débruitage dans l'espace latent → pixels  |  Scheduler: {scheduler}  |  Seed: {seed}",
            color="#f8fafc",
            fontsize=12,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout(rect=[0.02, 0.01, 0.99, 0.93])
        fig.savefig(output_path, facecolor=fig.get_facecolor())
        plt.close(fig)
