from __future__ import annotations

import argparse
import csv
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from app.ldm_engine import LDMEngine
from app.schemas import (
    ExperimentCategoryBlock,
    ExperimentResultsResponse,
    ExperimentRunRequest,
    ExperimentRunResult,
    ExperimentRunSummary,
    ExperimentSampleMetric,
    SchedulerName,
)

SCHEDULERS_BENCHMARK: list[SchedulerName] = ["DDIM", "Euler", "DPM-Solver++", "PNDM"]
CFG_BENCHMARK: list[float] = [3.0, 7.5, 12.0, 16.0]
RESOLUTION_BENCHMARK: list[tuple[int, int]] = [(384, 384), (512, 512), (768, 512)]


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip())
    return cleaned.strip("_").lower() or "run"


def _render_comparison_grid(
    *,
    title: str,
    subtitle: str,
    items: list[tuple[Image.Image, str, str]],
    output_path: Path,
) -> None:
    """Create a horizontal comparative Matplotlib figure with image labels and latency/VRAM stats."""
    n = len(items)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 4.8), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    if n == 1:
        axes = [axes]

    for ax, (img, header, stats) in zip(axes, items):
        ax.imshow(img)
        ax.set_title(header, color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel(stats, color="#94a3b8", fontsize=9.5, labelpad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")

    fig.suptitle(f"{title}\n{subtitle}", color="#e2e8f0", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.01, 0.02, 0.99, 0.90])
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


class ExperimentRunner:
    """
    Automated benchmark runner for the Master's LDM experimental study:
    1. Scheduler comparison (DDIM, Euler, DPM-Solver++, PNDM) at fixed seed
    2. Classifier-Free Guidance (CFG) scale comparison (3.0, 7.5, 12.0, 16.0)
    3. Spatial resolution scaling (384x384, 512x512, 768x512)
    4. Latent space evolution z_t -> D(z_t)

    Saves all images, comparative grids, metrics.json, and metrics.csv inside backend/outputs/experiments/<run_id>/
    so results computed on an RTX 4090 Ti can be shared directly with a dev teammate.
    """

    def __init__(self, engine: LDMEngine) -> None:
        self.engine = engine

    def run_campaign(self, request: ExperimentRunRequest) -> ExperimentRunResult:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        suffix = _slugify(request.run_name) if request.run_name else uuid.uuid4().hex[:6]
        run_id = f"exp_{timestamp}_{suffix}"
        run_dir = self.engine.experiments_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        all_metrics: list[ExperimentSampleMetric] = []
        categories: dict[str, ExperimentCategoryBlock] = {}

        # 1. Scheduler comparison at fixed seed, CFG=base_guidance_scale, 512x512
        sched_dir = run_dir / "schedulers"
        sched_samples: list[ExperimentSampleMetric] = []
        sched_grid_items: list[tuple[Image.Image, str, str]] = []
        for sched in SCHEDULERS_BENCHMARK:
            img, res = self.engine.generate_image(
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                scheduler=sched,
                num_inference_steps=request.num_inference_steps,
                guidance_scale=request.base_guidance_scale,
                width=512,
                height=512,
                seed=request.seed,
                save_dir=sched_dir,
                filename_prefix=f"scheduler_{_slugify(sched)}",
            )
            metric = ExperimentSampleMetric(
                category="schedulers",
                label=sched,
                scheduler=sched,
                num_inference_steps=res.num_inference_steps,
                guidance_scale=res.guidance_scale,
                width=res.width,
                height=res.height,
                seed=res.seed,
                inference_time_sec=res.inference_time_sec,
                time_per_step_sec=res.time_per_step_sec,
                vram_allocated_mb=res.vram_allocated_mb,
                vram_peak_mb=res.vram_peak_mb,
                image_url=res.image_url,
                filename=res.filename,
            )
            sched_samples.append(metric)
            all_metrics.append(metric)
            sched_grid_items.append((img, sched, f"{res.inference_time_sec:.2f}s  |  VRAM {res.vram_peak_mb:.0f} MB"))

        sched_grid_path = sched_dir / "grid_schedulers.png"
        _render_comparison_grid(
            title="Comparaison des Schedulers de Diffusion (Seed fixe)",
            subtitle=f"Seed={request.seed}  |  Steps={request.num_inference_steps}  |  CFG={request.base_guidance_scale}  |  512×512",
            items=sched_grid_items,
            output_path=sched_grid_path,
        )
        categories["schedulers"] = ExperimentCategoryBlock(
            title="Comparaison des Schedulers",
            description="Impact de l'algorithme d'intégration numérique (DDIM, Euler, DPM-Solver++, PNDM) à seed, steps et CFG identiques.",
            grid_image_url=self.engine.to_output_url(sched_grid_path),
            samples=sched_samples,
        )

        # 2. Guidance Scale (CFG) comparison: 3.0, 7.5, 12.0, 16.0
        cfg_dir = run_dir / "guidance_scale"
        cfg_samples: list[ExperimentSampleMetric] = []
        cfg_grid_items: list[tuple[Image.Image, str, str]] = []
        for cfg in CFG_BENCHMARK:
            img, res = self.engine.generate_image(
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                scheduler=request.base_scheduler,
                num_inference_steps=request.num_inference_steps,
                guidance_scale=cfg,
                width=512,
                height=512,
                seed=request.seed,
                save_dir=cfg_dir,
                filename_prefix=f"cfg_{str(cfg).replace('.', '_')}",
            )
            label = f"CFG {cfg:.1f}"
            metric = ExperimentSampleMetric(
                category="guidance_scale",
                label=label,
                scheduler=res.scheduler,
                num_inference_steps=res.num_inference_steps,
                guidance_scale=res.guidance_scale,
                width=res.width,
                height=res.height,
                seed=res.seed,
                inference_time_sec=res.inference_time_sec,
                time_per_step_sec=res.time_per_step_sec,
                vram_allocated_mb=res.vram_allocated_mb,
                vram_peak_mb=res.vram_peak_mb,
                image_url=res.image_url,
                filename=res.filename,
            )
            cfg_samples.append(metric)
            all_metrics.append(metric)
            cfg_grid_items.append((img, label, f"{res.inference_time_sec:.2f}s  |  VRAM {res.vram_peak_mb:.0f} MB"))

        cfg_grid_path = cfg_dir / "grid_guidance_scale.png"
        _render_comparison_grid(
            title="Impact du Classifier-Free Guidance (CFG)",
            subtitle=f"Seed={request.seed}  |  Scheduler={request.base_scheduler}  |  Steps={request.num_inference_steps}  |  512×512",
            items=cfg_grid_items,
            output_path=cfg_grid_path,
        )
        categories["guidance_scale"] = ExperimentCategoryBlock(
            title="Étude du Guidance Scale (CFG)",
            description="Compromis fidélité au prompt vs. diversité / saturation pour w ∈ {3.0, 7.5, 12.0, 16.0}.",
            grid_image_url=self.engine.to_output_url(cfg_grid_path),
            samples=cfg_samples,
        )

        # 3. Spatial resolution comparison: 384x384, 512x512, 768x512
        res_dir = run_dir / "resolution"
        res_samples: list[ExperimentSampleMetric] = []
        res_grid_items: list[tuple[Image.Image, str, str]] = []
        for width, height in RESOLUTION_BENCHMARK:
            img, res = self.engine.generate_image(
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                scheduler=request.base_scheduler,
                num_inference_steps=request.num_inference_steps,
                guidance_scale=request.base_guidance_scale,
                width=width,
                height=height,
                seed=request.seed,
                save_dir=res_dir,
                filename_prefix=f"res_{width}x{height}",
            )
            label = f"{width}×{height}"
            latent_label = f"z: {width // 8}×{height // 8}"
            metric = ExperimentSampleMetric(
                category="resolution",
                label=label,
                scheduler=res.scheduler,
                num_inference_steps=res.num_inference_steps,
                guidance_scale=res.guidance_scale,
                width=res.width,
                height=res.height,
                seed=res.seed,
                inference_time_sec=res.inference_time_sec,
                time_per_step_sec=res.time_per_step_sec,
                vram_allocated_mb=res.vram_allocated_mb,
                vram_peak_mb=res.vram_peak_mb,
                image_url=res.image_url,
                filename=res.filename,
            )
            res_samples.append(metric)
            all_metrics.append(metric)
            res_grid_items.append((img, f"{label} ({latent_label})", f"{res.inference_time_sec:.2f}s  |  VRAM {res.vram_peak_mb:.0f} MB"))

        res_grid_path = res_dir / "grid_resolution.png"
        _render_comparison_grid(
            title="Passage à l'échelle en Résolution Spatiale",
            subtitle=f"Seed={request.seed}  |  Scheduler={request.base_scheduler}  |  CFG={request.base_guidance_scale}  |  Facteur VAE f=8",
            items=res_grid_items,
            output_path=res_grid_path,
        )
        categories["resolution"] = ExperimentCategoryBlock(
            title="Étude de la Résolution Spatiale",
            description="Impact de la résolution (384×384, 512×512, 768×512) sur la taille latente (H/8 × W/8), la latence et la VRAM.",
            grid_image_url=self.engine.to_output_url(res_grid_path),
            samples=res_samples,
        )

        # 4. Latent space evolution
        latent_result = None
        if request.include_latent_evolution:
            latent_result = self.engine.capture_latent_evolution(
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                scheduler=request.base_scheduler,
                num_inference_steps=request.num_inference_steps,
                guidance_scale=request.base_guidance_scale,
                width=512,
                height=512,
                seed=request.seed,
                num_snapshots=6,
                save_dir=run_dir / "latent_evolution",
                run_id=f"{run_id}_latent",
            )

        metrics_json_path = run_dir / "metrics.json"
        metrics_csv_path = run_dir / "metrics.csv"

        result = ExperimentRunResult(
            run_id=run_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            model_id=self.engine.model_id,
            device=self.engine.device,
            gpu_name=self.engine.gpu_name,
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            seed=request.seed,
            num_inference_steps=request.num_inference_steps,
            base_scheduler=request.base_scheduler,
            base_guidance_scale=request.base_guidance_scale,
            metrics_json_url=self.engine.to_output_url(metrics_json_path),
            metrics_csv_url=self.engine.to_output_url(metrics_csv_path),
            categories=categories,
            latent_evolution=latent_result,
            all_metrics=all_metrics,
        )

        self._save_metrics_files(result, metrics_json_path, metrics_csv_path)
        return result

    @staticmethod
    def _save_metrics_files(result: ExperimentRunResult, json_path: Path, csv_path: Path) -> None:
        json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

        fieldnames = [
            "run_id",
            "category",
            "label",
            "scheduler",
            "num_inference_steps",
            "guidance_scale",
            "width",
            "height",
            "seed",
            "inference_time_sec",
            "time_per_step_sec",
            "vram_allocated_mb",
            "vram_peak_mb",
            "filename",
            "image_url",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for item in result.all_metrics:
                row = item.model_dump()
                row["run_id"] = result.run_id
                writer.writerow(row)

    def load_saved_results(self, run_id: Optional[str] = None) -> ExperimentResultsResponse:
        """
        Scan backend/outputs/experiments/*/metrics.json without loading the LDM model.
        Allows a teammate without a GPU to inspect all precomputed experiments seamlessly.
        """
        exp_root = self.engine.experiments_dir
        exp_root.mkdir(parents=True, exist_ok=True)

        run_files = sorted(
            exp_root.glob("*/metrics.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        summaries: list[ExperimentRunSummary] = []
        loaded_runs: dict[str, ExperimentRunResult] = {}

        for metrics_file in run_files:
            try:
                raw = json.loads(metrics_file.read_text(encoding="utf-8"))
                parsed = ExperimentRunResult.model_validate(raw)
                loaded_runs[parsed.run_id] = parsed
                summaries.append(
                    ExperimentRunSummary(
                        run_id=parsed.run_id,
                        created_at=parsed.created_at,
                        prompt=parsed.prompt,
                        seed=parsed.seed,
                        device=parsed.device,
                        gpu_name=parsed.gpu_name,
                        total_samples=len(parsed.all_metrics),
                    )
                )
            except Exception:
                continue

        selected: Optional[ExperimentRunResult] = None
        if summaries:
            if run_id and run_id in loaded_runs:
                selected = loaded_runs[run_id]
            else:
                selected = loaded_runs[summaries[0].run_id]

        return ExperimentResultsResponse(
            available_runs=summaries,
            selected_run=selected,
        )


def _cli() -> None:
    """Allow the GPU teammate to run the full experimental campaign directly from the terminal."""
    parser = argparse.ArgumentParser(description="Run automated LDM experimental campaign on GPU.")
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "A futuristic Moroccan courtyard library at golden hour, intricate zellige geometry, "
            "warm volumetric sunlight, architectural photography, 8k, highly detailed"
        ),
    )
    parser.add_argument(
        "--negative-prompt",
        type=str,
        default="blurry, low quality, distorted, deformed, watermark, text, artifacts",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--scheduler", type=str, default="DPM-Solver++", choices=SCHEDULERS_BENCHMARK)
    parser.add_argument("--cfg", type=float, default=7.5)
    parser.add_argument("--run-name", type=str, default="rtx_benchmark")
    parser.add_argument("--no-latent", action="store_true")
    args = parser.parse_args()

    engine = LDMEngine()
    runner = ExperimentRunner(engine)
    request = ExperimentRunRequest(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        num_inference_steps=args.steps,
        base_scheduler=args.scheduler,
        base_guidance_scale=args.cfg,
        include_latent_evolution=not args.no_latent,
        run_name=args.run_name,
    )
    result = runner.run_campaign(request)
    print(f"Campaign completed: {result.run_id}")
    print(f"Metrics JSON: {result.metrics_json_url}")
    print(f"Metrics CSV:  {result.metrics_csv_url}")


if __name__ == "__main__":
    _cli()
