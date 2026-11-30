from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


SchedulerName = Literal["DDIM", "Euler", "DPM-Solver++", "PNDM"]


class HealthResponse(BaseModel):
    status: str = "ok"
    device: str
    cuda_available: bool
    gpu_name: Optional[str] = None
    dtype: str
    model_id: str
    model_loaded: bool
    outputs_dir: str


class SchedulerInfo(BaseModel):
    id: SchedulerName
    name: str
    class_name: str
    description: str
    recommended_steps: int


class SchedulersResponse(BaseModel):
    schedulers: list[SchedulerInfo]


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000, description="Text prompt describing the target image.")
    negative_prompt: str = Field(
        default="blurry, low quality, distorted, deformed, watermark, text, oversaturated",
        max_length=1000,
        description="Concepts to steer the diffusion process away from.",
    )
    scheduler: SchedulerName = Field(default="DPM-Solver++", description="Diffusion sampling scheduler.")
    num_inference_steps: int = Field(default=30, ge=5, le=100, description="Number of denoising steps.")
    guidance_scale: float = Field(default=7.5, ge=1.0, le=20.0, description="Classifier-Free Guidance (CFG) scale.")
    width: int = Field(default=512, ge=256, le=1024, description="Image width in pixels (multiple of 8).")
    height: int = Field(default=512, ge=256, le=1024, description="Image height in pixels (multiple of 8).")
    seed: Optional[int] = Field(default=42, ge=0, le=2_147_483_647, description="Fixed random seed for reproducibility.")
    lora_name: Optional[str] = Field(default=None, description="Optional trained LoRA adapter directory name.")
    lora_scale: float = Field(default=0.85, ge=0.0, le=1.0, description="LoRA adapter weight scale (0.0 to 1.0).")

    @field_validator("width", "height")
    @classmethod
    def validate_multiple_of_eight(cls, value: int) -> int:
        if value % 8 != 0:
            raise ValueError("Width and height must be multiples of 8 for the LDM VAE (downsampling factor f=8).")
        return value


class GenerateResponse(BaseModel):
    image_url: str
    filename: str
    prompt: str
    negative_prompt: str
    scheduler: SchedulerName
    num_inference_steps: int
    guidance_scale: float
    width: int
    height: int
    seed: int
    inference_time_sec: float
    time_per_step_sec: float
    vram_allocated_mb: float
    vram_peak_mb: float
    device: str
    model_id: str
    created_at: str


class LatentEvolutionRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000)
    negative_prompt: str = Field(
        default="blurry, low quality, distorted, deformed, watermark, text",
        max_length=1000,
    )
    scheduler: SchedulerName = Field(default="DDIM")
    num_inference_steps: int = Field(default=30, ge=10, le=100)
    guidance_scale: float = Field(default=7.5, ge=1.0, le=20.0)
    width: int = Field(default=512, ge=256, le=1024)
    height: int = Field(default=512, ge=256, le=1024)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    num_snapshots: int = Field(default=6, ge=3, le=10, description="Number of intermediate denoising steps to capture.")

    @field_validator("width", "height")
    @classmethod
    def validate_multiple_of_eight(cls, value: int) -> int:
        if value % 8 != 0:
            raise ValueError("Width and height must be multiples of 8.")
        return value


class LatentStepSnapshot(BaseModel):
    step: int
    timestep: int
    latent_shape: list[int]
    latent_mean: float
    latent_std: float
    latent_image_url: str
    decoded_image_url: str


class LatentEvolutionResponse(BaseModel):
    run_id: str
    prompt: str
    scheduler: SchedulerName
    num_inference_steps: int
    guidance_scale: float
    width: int
    height: int
    seed: int
    inference_time_sec: float
    vram_peak_mb: float
    grid_image_url: str
    final_image_url: str
    snapshots: list[LatentStepSnapshot]
    created_at: str


class ExperimentRunRequest(BaseModel):
    prompt: str = Field(
        default=(
            "A futuristic Moroccan courtyard library at golden hour, intricate zellige geometry, "
            "warm volumetric sunlight, architectural photography, 8k, highly detailed"
        ),
        min_length=1,
        max_length=1000,
    )
    negative_prompt: str = Field(
        default="blurry, low quality, distorted, deformed, watermark, text, artifacts",
        max_length=1000,
    )
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    num_inference_steps: int = Field(default=30, ge=5, le=100)
    base_scheduler: SchedulerName = Field(default="DPM-Solver++")
    base_guidance_scale: float = Field(default=7.5, ge=1.0, le=20.0)
    include_latent_evolution: bool = Field(default=True)
    run_name: Optional[str] = Field(default=None, max_length=64)


class ExperimentSampleMetric(BaseModel):
    category: Literal["schedulers", "guidance_scale", "resolution"]
    label: str
    scheduler: str
    num_inference_steps: int
    guidance_scale: float
    width: int
    height: int
    seed: int
    inference_time_sec: float
    time_per_step_sec: float
    vram_allocated_mb: float
    vram_peak_mb: float
    image_url: str
    filename: str


class ExperimentCategoryBlock(BaseModel):
    title: str
    description: str
    grid_image_url: Optional[str] = None
    samples: list[ExperimentSampleMetric]


class ExperimentRunResult(BaseModel):
    run_id: str
    created_at: str
    model_id: str
    device: str
    gpu_name: Optional[str] = None
    prompt: str
    negative_prompt: str
    seed: int
    num_inference_steps: int
    base_scheduler: str
    base_guidance_scale: float
    metrics_json_url: str
    metrics_csv_url: str
    categories: dict[str, ExperimentCategoryBlock]
    latent_evolution: Optional[LatentEvolutionResponse] = None
    all_metrics: list[ExperimentSampleMetric]


class ExperimentRunSummary(BaseModel):
    run_id: str
    created_at: str
    prompt: str
    seed: int
    device: str
    gpu_name: Optional[str] = None
    total_samples: int


class ExperimentResultsResponse(BaseModel):
    available_runs: list[ExperimentRunSummary]
    selected_run: Optional[ExperimentRunResult] = None


class LoraModelInfo(BaseModel):
    name: str
    weights_file: str
    has_training_metrics: bool = False
    model_id: Optional[str] = None
    num_images: Optional[int] = None
    rank: Optional[int] = None
    lora_alpha: Optional[int] = None
    max_train_steps: Optional[int] = None
    training_time_sec: Optional[float] = None
    final_loss: Optional[float] = None
    created_at: Optional[str] = None


class LoraModelsResponse(BaseModel):
    models: list[LoraModelInfo]


class LoraCompareRequest(BaseModel):
    lora_name: str = Field(..., min_length=1, max_length=128)
    lora_scale: float = Field(default=0.85, ge=0.0, le=1.0)
    prompt: str = Field(..., min_length=1, max_length=1000)
    negative_prompt: str = Field(
        default="blurry, low quality, distorted, deformed, watermark, text, oversaturated",
        max_length=1000,
    )
    scheduler: SchedulerName = Field(default="DPM-Solver++")
    num_inference_steps: int = Field(default=30, ge=5, le=100)
    guidance_scale: float = Field(default=7.5, ge=1.0, le=20.0)
    width: int = Field(default=512, ge=256, le=1024)
    height: int = Field(default=512, ge=256, le=1024)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)

    @field_validator("width", "height")
    @classmethod
    def validate_multiple_of_eight(cls, value: int) -> int:
        if value % 8 != 0:
            raise ValueError("Width and height must be multiples of 8.")
        return value


class LoraCompareResponse(BaseModel):
    comparison_id: str
    lora_name: str
    lora_scale: float
    prompt: str
    negative_prompt: str
    scheduler: SchedulerName
    num_inference_steps: int
    guidance_scale: float
    width: int
    height: int
    seed: int
    base_image_url: str
    lora_image_url: str
    comparison_grid_url: str
    base_inference_time_sec: float
    lora_inference_time_sec: float
    base_vram_peak_mb: float
    lora_vram_peak_mb: float
    device: str
    model_id: str
    created_at: str


class LoraLossPoint(BaseModel):
    step: int
    loss: float
    smoothed_loss: float
    lr: float


class LoraTrainingMetricsResponse(BaseModel):
    lora_name: str
    model_id: str
    dataset_dir: str
    num_images: int
    rank: int
    lora_alpha: int
    lora_dropout: float = 0.05
    target_modules: list[str] = Field(default_factory=lambda: ["to_q", "to_k", "to_v", "to_out.0"])
    trainable_params: Optional[int] = None
    max_train_steps: int
    completed_steps: int
    learning_rate: float
    batch_size: int
    gradient_accumulation_steps: int
    resolution: int = 512
    mixed_precision: str = "fp16"
    seed: int = 42
    device: str = "cuda"
    gpu_name: Optional[str] = None
    training_time_sec: float
    final_loss: float
    min_loss: float
    created_at: str
    loss_curve_url: Optional[str] = None
    history: list[LoraLossPoint]

