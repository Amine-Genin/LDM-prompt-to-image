from __future__ import annotations

import logging
import os
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.experiments import ExperimentRunner
from app.ldm_engine import LDMEngine
from app.schemas import (
    ExperimentResultsResponse,
    ExperimentRunRequest,
    ExperimentRunResult,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    LatentEvolutionRequest,
    LatentEvolutionResponse,
    LoraCompareRequest,
    LoraCompareResponse,
    LoraModelsResponse,
    LoraTrainingMetricsResponse,
    SchedulersResponse,
)

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(
    title="LDM Prompt-to-Image & Experimental Study API",
    description=(
        "Backend académique basé sur 'High-Resolution Image Synthesis with Latent Diffusion Models' "
        "(Rombach et al., CVPR 2022) avec génération Prompt → Image, visualisation de l'espace latent "
        "et benchmarks automatisés."
    ),
    version="1.0.0",
)

cors_origins_raw = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://localhost:8080")
cors_origins = [origin.strip() for origin in cors_origins_raw.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = LDMEngine()
experiment_runner = ExperimentRunner(engine)

# Mount outputs and lora_weights folders so generated images, grids, metrics and loss curves are directly accessible
app.mount("/outputs", StaticFiles(directory=str(engine.outputs_dir)), name="outputs")
app.mount("/lora_weights", StaticFiles(directory=str(engine.lora_weights_dir)), name="lora_weights")


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def get_health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        device=engine.device,
        cuda_available=engine.cuda_available,
        gpu_name=engine.gpu_name,
        dtype=str(engine.dtype).replace("torch.", ""),
        model_id=engine.model_id,
        model_loaded=engine.is_loaded,
        outputs_dir=str(engine.outputs_dir),
    )


@app.get("/api/schedulers", response_model=SchedulersResponse, tags=["System"])
def get_schedulers() -> SchedulersResponse:
    return SchedulersResponse(schedulers=engine.get_schedulers_info())


@app.post("/api/generate", response_model=GenerateResponse, tags=["Generation"])
def generate_image(payload: GenerateRequest) -> GenerateResponse:
    try:
        _, response = engine.generate_image(
            prompt=payload.prompt,
            negative_prompt=payload.negative_prompt,
            scheduler=payload.scheduler,
            num_inference_steps=payload.num_inference_steps,
            guidance_scale=payload.guidance_scale,
            width=payload.width,
            height=payload.height,
            seed=payload.seed,
            lora_name=payload.lora_name,
            lora_scale=payload.lora_scale,
        )
        return response
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logging.exception("Error during image generation")
        raise HTTPException(status_code=500, detail=f"Erreur lors de la génération LDM : {exc}") from exc


@app.post("/api/latent-evolution", response_model=LatentEvolutionResponse, tags=["Latent Space"])
def latent_evolution(payload: LatentEvolutionRequest) -> LatentEvolutionResponse:
    try:
        return engine.capture_latent_evolution(
            prompt=payload.prompt,
            negative_prompt=payload.negative_prompt,
            scheduler=payload.scheduler,
            num_inference_steps=payload.num_inference_steps,
            guidance_scale=payload.guidance_scale,
            width=payload.width,
            height=payload.height,
            seed=payload.seed,
            num_snapshots=payload.num_snapshots,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logging.exception("Error during latent evolution capture")
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'extraction latente : {exc}") from exc


@app.post("/api/experiments/run", response_model=ExperimentRunResult, tags=["Experiments"])
def run_experiments(payload: ExperimentRunRequest) -> ExperimentRunResult:
    try:
        return experiment_runner.run_campaign(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logging.exception("Error during experimental campaign")
        raise HTTPException(status_code=500, detail=f"Erreur lors de la campagne expérimentale : {exc}") from exc


@app.get("/api/experiments/results", response_model=ExperimentResultsResponse, tags=["Experiments"])
def get_experiment_results(
    run_id: Optional[str] = Query(default=None, description="Optional run_id to load; defaults to latest run."),
) -> ExperimentResultsResponse:
    return experiment_runner.load_saved_results(run_id=run_id)


@app.get("/api/lora/models", response_model=LoraModelsResponse, tags=["LoRA"])
def list_lora_models() -> LoraModelsResponse:
    return LoraModelsResponse(models=engine.list_lora_models())


@app.post("/api/lora/compare", response_model=LoraCompareResponse, tags=["LoRA"])
def compare_lora(payload: LoraCompareRequest) -> LoraCompareResponse:
    try:
        return engine.compare_base_vs_lora(
            lora_name=payload.lora_name,
            lora_scale=payload.lora_scale,
            prompt=payload.prompt,
            negative_prompt=payload.negative_prompt,
            scheduler=payload.scheduler,
            num_inference_steps=payload.num_inference_steps,
            guidance_scale=payload.guidance_scale,
            width=payload.width,
            height=payload.height,
            seed=payload.seed,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logging.exception("Error during LoRA Avant/Après comparison")
        raise HTTPException(status_code=500, detail=f"Erreur lors de la comparaison LoRA : {exc}") from exc


@app.get("/api/lora/training-metrics/{lora_name}", response_model=LoraTrainingMetricsResponse, tags=["LoRA"])
def get_lora_training_metrics(lora_name: str) -> LoraTrainingMetricsResponse:
    try:
        return engine.get_lora_training_metrics(lora_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logging.exception("Error loading LoRA training metrics")
        raise HTTPException(status_code=500, detail=f"Erreur lors de la lecture des métriques LoRA : {exc}") from exc
