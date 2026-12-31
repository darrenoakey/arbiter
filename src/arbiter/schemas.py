"""Request and response schemas for all Arbiter job types."""

from __future__ import annotations

import math
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _strict_attention_strengths(value: object) -> list[float] | None:
    if value is None:
        return None
    if type(value) is not list:
        raise ValueError(
            "end_image_attention_strengths must be a JSON list or null"
        )
    strengths = []
    for item in value:
        if type(item) is bool or not isinstance(item, (int, float)):
            raise ValueError(
                "end_image_attention_strengths entries must be JSON numbers"
            )
        number = float(item)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(
                "end_image_attention_strengths entries must be finite and in [0, 1]"
            )
        strengths.append(number)
    return strengths


# --- Job type enum ---


class JobType(str, Enum):
    BACKGROUND_REMOVE = "background-remove"
    CAPTION = "caption"
    QUERY = "query"
    DETECT = "detect"
    POINT = "point"
    TRANSCRIBE = "transcribe"
    TTS_CUSTOM = "tts-custom"
    TTS_CLONE = "tts-clone"
    TTS_DESIGN = "tts-design"
    TTS_KOKORO = "tts-kokoro"
    TTS_BREEZE = "tts-breeze"
    TALKING_HEAD = "talking-head"
    TALKING_HEAD_SADTALKER = "talking-head-sadtalker"
    LIPSYNC = "lipsync"
    VIDEO_ID_LORA_ENCODE = "video-id-lora-encode"
    VIDEO_ID_LORA = "video-id-lora"
    VIDEO_GENERATE = "video-generate"
    VIDEO_GENERATE_H3 = "video-generate-h3"
    VIDEO_GENERATE_FAST_H3 = "video-generate-fast-h3"
    LTX25_ENCODE = "ltx25-encode"
    LTX25_DENOISE1 = "ltx25-denoise1"
    AESTHETIC_SCORE = "aesthetic-score"
    REFERENCE_IMAGE_EDIT = "reference-image-edit"
    QWEN_IMAGE = "qwen-image"
    QWEN_IMAGE_HERETIC = "qwen-image-heretic"
    QWEN_IMAGE_SGLANG = "qwen-image-sglang"
    QWEN_IMAGE_TURBO = "qwen-image-turbo"
    IRIS_3B = "iris-3b"
    MING_IMAGE_DESIGN = "ming-image-design"
    FLUX3_KLEIN_BF16 = "flux3-klein-bf16"
    FLUX3_KLEIN_FP8 = "flux3-klein-fp8"
    FLUX3_KLEIN_NVFP4 = "flux3-klein-nvfp4"
    MOSS_IMAGE = "moss-image"
    PH3_IMAGE_COMFY = "p-h3-image-comfy"
    MINIMAX_H3_IMAGE = "minimax-h3-image"
    MINIMAX_H3_IMAGE_ORBITQUANT = "minimax-h3-image-orbitquant-w4a8"
    MINIMAX_H3_IMAGE_SGLANG_MXFP8 = "minimax-h3-image-sglang-mxfp8"
    TTS_VOXTRAL = "tts-voxtral"
    LORA_TRAIN = "lora-train"
    FINE_TUNE = "fine-tune"
    EMBED_TEXT = "embed-text"
    DEMUCS = "demucs"
    VOCAL_STEM = "vocal-stem"
    RVC_TRAIN = "rvc-train"
    RVC_CONVERT = "rvc-convert"
    VOICE_FIT = "voice-fit"
    MUSIC_GENERATE = "music-generate"
    MUSIC_GENERATE_YUE2 = "music-generate-yue2"
    PHOTO_ENHANCE = "photo-enhance"
    IMAGE_TO_3D = "image-to-3d"
    ROUTING_DECIDE_TRAIN = "routing-decide-train"
    MINI_AGI_READ = "mini-agi-read"
    NIMBLE_SCORE = "nimble-score"
    CLEF_SCORE = "clef-score"
    CLEF_FLASH_SCORE = "clef-flash-score"
    QLABS_NOISE_TRAIN = "qlabs-noise-train"
    INTENTIONAL_MOE_EXPERIMENT = "intentional-moe-experiment"
    VOICE_BENCH_MOSHI = "voice-bench-moshi"
    VOICE_BENCH_KYUTAI = "voice-bench-kyutai"
    VOICE_BENCH_MINICPMO = "voice-bench-minicpmo"


# Maps job type to model_id
JOB_TYPE_TO_MODEL: dict[str, str] = {
    "background-remove": "birefnet",
    "caption": "moondream",
    "query": "moondream",
    "detect": "moondream",
    "point": "moondream",
    "transcribe": "whisper-large",
    "tts-custom": "tts-custom",
    "tts-clone": "tts-clone",
    "tts-design": "tts-design",
    "tts-kokoro": "tts-kokoro",
    "tts-breeze": "tts-breeze",
    "talking-head": "sonic",
    "talking-head-sadtalker": "sadtalker",
    "lipsync": "latentsync",
    "video-id-lora-encode": "id-lora-encode",
    "video-id-lora": "id-lora",
    "video-generate": "ltx2",
    "video-generate-h3": "minimax-h3-local",
    "video-generate-fast-h3": "minimax-fast-h3",
    "ltx25-encode": "ltx25-encode",
    "ltx25-denoise1": "ltx25-denoise1",
    "aesthetic-score": "aesthetic-scorer",
    "reference-image-edit": "reference-image-edit",
    "qwen-image": "qwen-image-2.1",
    "qwen-image-heretic": "qwen-image-2.1-heretic",
    "qwen-image-sglang": "qwen-image-2.1-sglang",
    "qwen-image-turbo": "qwen-image-2.1-turbo",
    "iris-3b": "iris-3b",
    "ming-image-design": "ming-image-0.1-design",
    "flux3-klein-bf16": "flux3-klein-bf16",
    "flux3-klein-fp8": "flux3-klein-fp8",
    "flux3-klein-nvfp4": "flux3-klein-nvfp4",
    "moss-image": "moss-image-sft",
    "p-h3-image-comfy": "p-h3-image-comfy-w4a8",
    "minimax-h3-image": "minimax-h3-image",
    "minimax-h3-image-orbitquant-w4a8": "minimax-h3-image-orbitquant-w4a8",
    "minimax-h3-image-sglang-mxfp8": "minimax-h3-image-sglang-mxfp8",
    "tts-voxtral": "tts-voxtral",
    "lora-train": "lora-train",
    "fine-tune": "fine-tune",
    "embed-text": "embed-text",
    "demucs": "demucs",
    "vocal-stem": "vocal-stem",
    "rvc-train": "rvc-train",
    "rvc-convert": "rvc-convert",
    "voice-fit": "voice-fit",
    "music-generate": "music-generate",
    "music-generate-yue2": "yue2",
    "photo-enhance": "photo-enhance",
    "image-to-3d": "trellis2",
    "routing-decide-train": "routing-decide",
    "nimble-score": "nimble-scorer",
    "clef-score": "clef-scorer",
    "clef-flash-score": "clef-flash-scorer",
    "qlabs-noise-train": "qlabs-noise-train",
    "intentional-moe-experiment": "intentional-moe-experiment",
    "mini-agi-read": "mini-agi",
    "voice-bench-moshi": "voice-bench-moshi",
    "voice-bench-kyutai": "voice-bench-kyutai",
    "voice-bench-minicpmo": "voice-bench-minicpmo",
}


# --- Job submission ---


class JobSubmitRequest(BaseModel):
    type: JobType
    params: dict = Field(default_factory=dict)


class JobSubmitResponse(BaseModel):
    job_id: str
    status: str = "queued"
    model: str
    estimated_seconds: Optional[float] = None


# --- Job status ---


class JobState(str, Enum):
    QUEUED = "queued"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobState
    model: str
    created_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: Optional[str] = None
    result: Optional[dict] = None


# --- System status ---


class ModelStatus(BaseModel):
    id: str
    state: str
    memory_gb: float
    active_jobs: int = 0
    queued_jobs: int = 0
    idle_seconds: Optional[float] = None


class SystemStatus(BaseModel):
    vram_budget_gb: float
    vram_used_gb: float
    models: list[ModelStatus]
    queue: dict[str, int]  # state -> count


class HealthResponse(BaseModel):
    status: str = "ok"
    uptime_seconds: float = 0


# --- Per-job-type parameter schemas (for validation) ---


class BackgroundRemoveParams(BaseModel):
    image: Optional[str] = None
    image_file: Optional[str] = None


class CaptionParams(BaseModel):
    image: Optional[str] = None  # base64
    image_file: Optional[str] = None  # local path on spark
    length: str = "normal"


class QueryParams(BaseModel):
    image: Optional[str] = None
    image_file: Optional[str] = None
    question: str


class DetectParams(BaseModel):
    image: Optional[str] = None
    image_file: Optional[str] = None
    object: str


class PointParams(BaseModel):
    image: Optional[str] = None
    image_file: Optional[str] = None
    object: str


class TranscribeParams(BaseModel):
    audio: Optional[str] = None  # base64
    audio_file: Optional[str] = None
    language: Optional[str] = "en"


class TTSCustomParams(BaseModel):
    text: str
    speaker: str = "Aiden"
    language: str = "English"
    temperature: float = 0.9


class TTSCloneParams(BaseModel):
    text: str
    ref_audio: Optional[str] = None  # base64
    ref_audio_file: Optional[str] = None
    ref_text: Optional[str] = None
    language: str = "English"
    temperature: float = 0.9


class TTSDesignParams(BaseModel):
    text: str
    voice_description: str = "A clear neutral voice."
    language: str = "English"
    temperature: float = 0.9


class TTSKokoroParams(BaseModel):
    # Single-line mode: text (+ voice/speed). Batch mode: items=[{text,voice,speed}]
    # synthesized in one job and returned as one concatenated wav + item_samples.
    text: str = ""
    voice: str = "af_heart"  # name or weighted blend "af_heart*0.6+am_michael*0.4"
    speed: float = 1.0
    lang_code: str = ""  # "" → derive from voice prefix (a/b/...)
    items: Optional[list[dict]] = None
    gap_seconds: float = 0.0


class TTSBreezeParams(BaseModel):
    # Single-line mode: text (+ instruction for voice design, or
    # ref_audio+ref_text for cloning, or all three for voice direction).
    # Batch mode: items=[{text, instruction?, ref_audio?, ref_text?, ...}]
    # synthesized in one job, returned as one concatenated wav + item_samples.
    text: str = ""
    instruction: Optional[str] = None  # natural-language voice design/direction
    speaker: str = "S0"  # speaker tag prefix the model was trained with
    ref_audio: Optional[str] = None  # base64 wav reference clip
    ref_audio_file: Optional[str] = None  # staged path on spark
    ref_text: Optional[str] = None  # exact transcript of the reference clip
    cfg_scale: float = 1.0  # ~4 strengthens instruction-following
    seed: int = 42
    items: Optional[list[dict]] = None
    gap_seconds: float = 0.0
    # Batch-only: shared named reference clips (name -> base64 wav) so every
    # line from one speaker reuses ONE inline copy; items select via "ref".
    refs: Optional[dict[str, str]] = None
    ref_texts: Optional[dict[str, str]] = None  # name -> exact transcript


class TalkingHeadParams(BaseModel):
    image: Optional[str] = None
    image_file: Optional[str] = None
    audio: Optional[str] = None
    audio_file: Optional[str] = None
    dynamic_scale: float = 1.0
    seed: Optional[int] = None


class TalkingHeadSadTalkerParams(BaseModel):
    image: Optional[str] = None
    image_file: Optional[str] = None
    audio: Optional[str] = None
    audio_file: Optional[str] = None
    size: int = 256
    facerender: str = "pirender"
    expression_scale: float = 1.0
    preprocess: str = "crop"
    enhancer: str = ""
    still: bool = False


class LipsyncParams(BaseModel):
    video: Optional[str] = None
    video_file: Optional[str] = None
    audio: Optional[str] = None
    audio_file: Optional[str] = None
    inference_steps: int = 20
    guidance_scale: float = 1.5


class VideoSegmentParams(BaseModel):
    description: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    start_image_b64: str = ""
    end_image_b64: str = ""


class IDLoraEncodeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1, max_length=12000)
    force: bool = False

    @field_validator("prompt")
    @classmethod
    def structured_prompt(cls, value: str) -> str:
        if not all(marker in value for marker in ("[VISUAL]:", "[SPEECH]:", "[SOUNDS]:")):
            raise ValueError("ID-LoRA prompt requires [VISUAL]:, [SPEECH]:, and [SOUNDS]: sections")
        return value


class IDLoraParams(IDLoraEncodeParams):
    encoded_file: str = Field(min_length=1)
    image_file: str = Field(min_length=1)
    ref_audio_file: str = Field(min_length=1)
    width: int = Field(default=512, ge=256, le=1024, multiple_of=32)
    height: int = Field(default=512, ge=256, le=1024, multiple_of=32)
    num_frames: int = Field(default=121, ge=9, le=241)
    seed: int = Field(default=42, ge=0, le=2147483647)
    steps: int = Field(default=30, ge=1, le=50)

    @field_validator("num_frames")
    @classmethod
    def frame_clock(cls, value: int) -> int:
        if (value - 1) % 8:
            raise ValueError("ID-LoRA num_frames must be 8*n+1")
        return value


class VideoGenerateParams(BaseModel):
    segments: list[VideoSegmentParams]
    audio_b64: str  # base64-encoded audio file
    resolution: str = "large"
    fps: int = 25
    seed: int = 42
    chunk_frames: int = 121


class VideoGenerateH3Params(BaseModel):
    prompt: str = ""
    first_image_b64: str = ""
    last_image_b64: str = ""
    first_image_file: Optional[str] = None
    last_image_file: Optional[str] = None
    duration: int = 6
    width: int = 960
    height: int = 544
    seed: int = 42
    num_inference_steps: int = 8


class LTX25ImageConditioningParams(BaseModel):
    path: str
    frame_idx: int
    strength: float = 1.0
    crf: int | None = None


class LTX25EncodeParams(BaseModel):
    prompt: str = ""
    description: Optional[str] = None
    negative_prompt: Optional[str] = None
    audio_file: str
    audio_start_time: float = 0.0
    audio_duration: float
    image_file: Optional[str] = None
    images: list[LTX25ImageConditioningParams] = []
    num_frames: int
    height: int = 1088
    width: int = 1920
    fps: float = 25.0
    seed: int = 42
    chunk_index: int = 0
    end_image_attention_strengths: list[float] | None = None

    @field_validator("end_image_attention_strengths", mode="before")
    @classmethod
    def _strict_end_image_attention_strengths(
        cls, value: object
    ) -> list[float] | None:
        return _strict_attention_strengths(value)


class LTX25Denoise1Params(BaseModel):
    encoded_file: str
    audio_file: str
    start_time: float = 0.0
    fps: float = 25.0
    num_inference_steps: int = 30
    a2v_guidance_scale: float = 3.0  # stage-1 audio-conditioning guidance; >= 1.0
    # Opt-in. False preserves combined_image_conditionings frame-0 replacement.
    stage1_guiding_keyframes: bool = False
    # Opt-in interior slots. 0 preserves the historical endpoint-only bundle.
    generated_keyframes: int = 0
    # Explicit interior pixel frames. Empty preserves even-spacing/off behavior.
    generated_keyframe_positions: list[int] = []
    # Opt-in. False keeps the historical stage-2 end-image rebuild.
    stage2_drop_end_image: bool = False
    # Opt-in. None leaves the encoded end-anchor strength unchanged.
    end_image_strength: float | None = None
    end_image_attention_strengths: list[float] | None = None

    @field_validator("end_image_attention_strengths", mode="before")
    @classmethod
    def _strict_end_image_attention_strengths(
        cls, value: object
    ) -> list[float] | None:
        return _strict_attention_strengths(value)

    @field_validator("end_image_strength", mode="before")
    @classmethod
    def _strict_end_image_strength(cls, value: object) -> float | None:
        if value is None:
            return None
        if type(value) is bool or not isinstance(value, (int, float)):
            raise ValueError(
                "end_image_strength must be a JSON number, "
                f"got {type(value).__name__}"
            )
        if value <= 0 or value > 1:
            raise ValueError(
                f"end_image_strength must be in (0, 1], got {value}"
            )
        return float(value)

    @field_validator("stage2_drop_end_image", mode="before")
    @classmethod
    def _strict_stage2_drop_end_image(cls, value: object) -> bool:
        if type(value) is not bool:
            raise ValueError(
                "stage2_drop_end_image must be a JSON boolean, "
                f"got {type(value).__name__}"
            )
        return value

    @field_validator("generated_keyframe_positions", mode="before")
    @classmethod
    def _strict_generated_keyframe_positions(cls, value: object) -> list[int]:
        if type(value) is not list:
            raise ValueError(
                "generated_keyframe_positions must be a JSON list, "
                f"got {type(value).__name__}"
            )
        if len(value) > 8:
            raise ValueError(
                f"generated_keyframe_positions must contain at most 8 frames, got {len(value)}"
            )
        positions = []
        for item in value:
            if type(item) is not int:
                raise ValueError(
                    "generated_keyframe_positions entries must be JSON integers, "
                    f"got {type(item).__name__}"
                )
            if item < 0:
                raise ValueError(
                    f"generated_keyframe_positions must be non-negative, got {item}"
                )
            positions.append(item)
        if positions != sorted(set(positions)):
            raise ValueError(
                "generated_keyframe_positions must be strictly increasing"
            )
        return positions

    @field_validator("stage1_guiding_keyframes", mode="before")
    @classmethod
    def _strict_stage1_guiding_keyframes(cls, value: object) -> bool:
        if type(value) is not bool:
            raise ValueError(
                "stage1_guiding_keyframes must be a JSON boolean, "
                f"got {type(value).__name__}"
            )
        return value

    @field_validator("generated_keyframes", mode="before")
    @classmethod
    def _strict_generated_keyframes(cls, value: object) -> int:
        if type(value) is not int:
            raise ValueError(
                "generated_keyframes must be a JSON integer, "
                f"got {type(value).__name__}"
            )
        if value < 0 or value > 8:
            raise ValueError(
                f"generated_keyframes must be in [0, 8], got {value}"
            )
        return value


class AestheticScoreParams(BaseModel):
    image: Optional[str] = None
    image_file: Optional[str] = None
    images_file: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def exclusive_batch(self) -> AestheticScoreParams:
        if self.images_file is not None and (self.image or self.image_file):
            raise ValueError("images_file cannot be combined with image or image_file")
        return self


class ReferenceImageEditParams(BaseModel):
    """Reference render of an existing image; an input image is mandatory."""

    prompt: str
    image: Optional[str] = None  # base64
    image_file: Optional[str] = None
    steps: int = 4
    guidance_scale: float = 1.0
    seed: int = 42


class QwenImageParams(BaseModel):
    """Qwen-Image-2.1 unified generation: prompt alone is text-to-image,
    prompt + image is editing/enhancement/multi-reference composition."""

    prompt: str
    image: Optional[str] = None  # base64 condition image (edit mode)
    image_file: Optional[str] = None  # staged path on spark
    negative_prompt: Optional[str] = None  # only used with true_cfg_scale > 1
    steps: int = 40
    true_cfg_scale: float = 1.0  # model is meant to be sampled without guidance
    seed: int = 42
    width: Optional[int] = None  # both or neither; snapped to /16, cap 2752
    height: Optional[int] = None
    output_resolution: int = 1024  # target side for T2I default and edit mode


class QwenImageTurboParams(QwenImageParams):
    """Qwen-Image-2.1-Turbo. The checkpoint schedule is 8 steps; a different
    ``steps`` value is recorded but does not override ``sample_sigmas``."""

    steps: int = 8
    use_kv_cache: bool = True


class Iris3BParams(BaseModel):
    """Iris-3B pixel-space text-to-image. Card defaults are 100 steps and CFG 3."""

    prompt: str
    negative_prompt: Optional[str] = None
    steps: int = 100
    cfg_scale: float = 3.0
    seed: int = 42
    width: Optional[int] = None
    height: Optional[int] = None


class MingImageDesignParams(BaseModel):
    """Ming-Image-0.1-Design. Card defaults are 12 steps and CFG 1.0."""

    prompt: str
    steps: int = 12
    cfg_scale: float = 1.0
    seed: int = 42
    width: Optional[int] = None
    height: Optional[int] = None


class Flux3KleinParams(BaseModel):
    """FLUX 3 Image Klein distilled text-to-image (owner benchmark, exact
    precision per job type). 16 steps, no CFG, no prompt upsampler. Unknown
    keys are rejected so a CFG/upsampler/reference request can never be
    silently run as a different benchmark condition."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1, max_length=16000)
    seed: int = Field(default=42, ge=0, le=2**63 - 1)
    width: int = Field(default=1024, ge=64, le=4096, multiple_of=16)
    height: int = Field(default=1024, ge=64, le=4096, multiple_of=16)
    steps: int = Field(default=16, ge=1, le=64)


class MossImageParams(BaseModel):
    """MOSS-Image-5B (OpenMOSS MOSS-Image-SFT) text-to-image (owner-requested
    comparison adapter, 2026-10-17). Card-exact defaults: 50 steps, CFG
    guidance_scale 3.0, negative-branch skip-layer guidance on layer 22,
    sides multiples of 16 with a 4M total-pixel cap. T2I only — image
    conditioning and CFG aliases are rejected so a comparison row can never
    be silently run under a different condition."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1, max_length=16000)
    negative_prompt: str = Field(default="", max_length=16000)
    seed: int = Field(default=42, ge=0, le=2**63 - 1)
    width: int = Field(default=1024, ge=256, le=2048, multiple_of=16)
    height: int = Field(default=1024, ge=256, le=2048, multiple_of=16)
    steps: int = Field(default=50, ge=1, le=100)
    guidance_scale: float = Field(default=3.0, ge=0.0, le=10.0)
    uncond_skip_layers: Optional[list[int]] = None  # default [22]; [] disables

    @field_validator("uncond_skip_layers", mode="before")
    @classmethod
    def _strict_skip_layers(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, list):
            raise ValueError("uncond_skip_layers must be a JSON list or null")
        for entry in value:
            if isinstance(entry, bool) or not isinstance(entry, int):
                raise ValueError("uncond_skip_layers entries must be integers")
            if not 0 <= entry <= 41:
                raise ValueError("uncond_skip_layers entries must be in [0, 41]")
        return value


class PH3ImageComfyParams(BaseModel):
    """P-H3-Image Comfy W4A8 owner comparison: 8 steps, no CFG, prompt-as-written
    at 1024² by default; native 8 MP must be explicit. Upsampling is not
    available in this matched-prompt adapter."""

    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(..., min_length=1, max_length=16000)
    seed: int = Field(default=42, ge=0, le=2**63 - 1)
    width: int = Field(default=1024, ge=256, le=4096, multiple_of=32)
    height: int = Field(default=1024, ge=256, le=4096, multiple_of=32)
    steps: Literal[8] = 8
    prompt_upsampling: Literal[False] = False

    @field_validator("prompt")
    @classmethod
    def _nonblank_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be blank")
        return value


class MiniMaxH3ImageParams(BaseModel):
    """New MiniMax-H3-Image still-image model; fixed distilled six-step
    sampling, no CFG/negative prompt/prompt enhancement."""

    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(..., min_length=1, max_length=16000)
    seed: int = Field(default=42, ge=0, le=2**63 - 1)
    lane: Literal["controlled-1024", "recommended-4096"] = "controlled-1024"
    width: Optional[int] = None
    height: Optional[int] = None
    guidance_scale: Literal[1] = 1
    license_confirmed: Literal[True]
    license_confirmation_ref: str = Field(..., min_length=8, max_length=200)

    @field_validator("prompt", "license_confirmation_ref")
    @classmethod
    def _nonblank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be blank")
        return value


class ImageTo3DParams(BaseModel):
    image: Optional[str] = None  # base64; RGBA with real alpha skips BiRefNet
    image_file: Optional[str] = None  # staged path on spark
    resolution: Literal[512, 1024, 1536] = 1024
    steps: int = Field(default=12, ge=1, le=50)
    seed: int = Field(default=42, ge=0, le=4294967295)
    texture_size: Literal[1024, 2048, 4096] = 2048
    decimation: int = Field(default=500000, ge=100000, le=1000000)
    include_stl: bool = False  # untextured geometry-only STL beside result.glb


class PhotoEnhanceParams(BaseModel):
    """Full photo-enhance pipeline: detail recovery, reference render, guided
    photometric climb. Everything runs on spark; the caller only submits."""

    image: Optional[str] = None  # base64
    image_file: Optional[str] = None  # staged path on spark
    turns: int = 45
    candidates: int = 6
    detail: bool = True
    seed: int = 42
    stage: str = "full"  # "full" | "probe" (SeedVR2 detail pass only, for bring-up)
    why: Optional[str] = None


class NimbleScoreParams(BaseModel):
    suite: Literal["decision-v4", "transfer-v4"]
    dataset_file: str = Field(..., min_length=1)


class ClefScoreParams(BaseModel):
    """Score a staged JSONL of label-free SystemOne requests with pinned Clef."""

    dataset_file: str = Field(..., min_length=1)
    dataset_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    max_length: int = Field(default=16384, ge=256, le=65536)


class RoutingDecideTrainParams(BaseModel):
    """Fine-tune GLiNER2.5-Decide on a staged train/test split."""

    dataset_file: str
    max_len: int = Field(default=256, ge=64, le=512)
    num_epochs: int = Field(default=1, ge=1, le=2)
    batch_size: int = Field(default=4, ge=1, le=16)
    lora_r: int = Field(default=8, ge=1, le=32)
    lora_alpha: int = Field(default=16, ge=1, le=64)
    seed: int = Field(default=42, ge=0, le=4294967295)


class MiniAgiReadParams(BaseModel):
    """One bounded mini-AGI reading chunk over a run set up on spark."""

    run: str = Field(default="mnemnos", pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    minutes: float = Field(default=26.0, gt=0, le=30)
    samples: bool = True


class IntentionalMoEExperimentParams(BaseModel):
    """One fixed synthetic experiment; no caller-supplied model/data/parameters."""

    model_config = ConfigDict(extra="forbid")
    force: bool = False


class QlabsNoiseTrainParams(BaseModel):
    """Train the fixed 37.7M qlabs noise model (D512 L8 H8 vocab4096).

    Only the run schedule is caller-tunable; the architecture, data, and
    kernels are owned by the pinned qlabs-noise-spark experiment file.
    Sequence must be a kernel-grid multiple of 64.
    """

    steps: int = Field(default=100, ge=1, le=500)
    batch: int = Field(default=2, ge=1, le=4)
    sequence: Literal[64, 128, 256] = 64
    seed: int = Field(default=0, ge=0, le=9999)


class TTSVoxtralParams(BaseModel):
    text: str
    voice: str = "alloy"
    language: str = "English"
    temperature: float = 0.7
    speed: float = 1.0


class LoraTrainParams(BaseModel):
    data_dir: str
    model_name: str
    run_name: Optional[str] = None
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    batch_size: int = 4
    grad_accum_steps: int = 4
    num_epochs: int = 1
    max_iters: int = 0
    max_seq_length: int = 2048
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    save_steps: int = 500
    eval_steps: int = 500
    load_in_4bit: bool = True
    full_finetune: bool = False
    mask_prompt: bool = True
    export_merged: bool = True
    export_format: str = "merged_16bit"
    export_dir: Optional[str] = None
    chat_template: Optional[str] = None


class FineTuneParams(LoraTrainParams):
    pass


class EmbedTextParams(BaseModel):
    texts: Optional[list[str]] = None
    text: Optional[str] = None
    task: str = "search_document"
    batch_size: int = 16


class DemucsParams(BaseModel):
    audio: Optional[str] = None  # base64
    audio_file: Optional[str] = None
    return_b64: bool = False  # inline vocals/accompaniment base64 in the result
    duration: Optional[float] = None  # optional hint for time estimation


class VocalStemParams(BaseModel):
    """vocal-stem: Demucs htdemucs separation + loudness normalization.

    audio_file is REQUIRED — an absolute path on spark's local disk (the
    renderer stages its master there). Unlike `demucs`, no base64 input:
    this job exists to normalize the on-disk master, so it operates on the
    file directly and lands outputs in the job's output_dir.
    """

    audio_file: str  # absolute path on spark; must exist
    model: str = "htdemucs"  # the ONLY supported separator; anything else is rejected
    target_lufs: float = -14.0  # integrated-loudness target for vocals_normalized.wav
    duration: Optional[float] = None  # optional hint for time estimation


class RvcTrainParams(BaseModel):
    name: str  # voice/model id (sanitized -> stable model dir)
    dataset_b64: Optional[str] = None  # zip of wavs, or a single wav
    dataset_file: Optional[str] = None  # path to a dir of wavs, a zip, or a wav
    epochs: int = 300
    sample_rate: int = 40000
    batch_size: int = 4
    f0_method: str = "rmvpe"


class VoiceBenchParams(BaseModel):
    """Controlled voice-benchmark scenario (MiniCPM-o vs Moshi vs Kyutai cascade).

    The scripted utterances u1..u4 are 24 kHz 16-bit mono wavs staged through
    the arbiter inbox (`*_file` params). The adapter streams them at real time
    into the model path and measures latencies with in-process monotonic clocks.
    """

    scenario: Literal["eou", "interrupt", "talkover", "vadprobe"] = "eou"
    run_index: int = 0
    u1_file: str
    u2_file: str
    u3_file: str
    u4_file: str
    interrupt_after_s: float = 1.5
    talkover_after_s: float = 1.0
    max_response_s: float = 45.0
    vad_head: int = 0  # kyutai cascade: semantic-VAD pause head (0=0.5s)
    flush_s: float = 0.6  # kyutai cascade: drain time after endpoint


class VoiceFitParams(BaseModel):
    name: str  # voice id -> /home/darren/voice-models/<name>.pt
    targets_dir: Optional[str] = None  # spark-local dir of *.wav + sibling *.txt
    targets_file: Optional[str] = None  # staged zip (or dir) of the same layout
    seed_voice: str = "auto"  # stock voice name, or "auto" embedding search
    exclude: Optional[str] = None  # comma-separated voices excluded from auto seed
    init_pack: Optional[str] = None  # prior fit name under voice-models/, or abs .pt path
    steps: int = 300
    lr: float = 0.05
    w_self: float = 0.5
    w_reg: float = 1.0
    eval_every: int = 10


class RvcConvertParams(BaseModel):
    model: str  # trained model id or absolute .pth path
    audio: Optional[str] = None  # base64
    audio_file: Optional[str] = None
    transpose: int = 0  # semitone pitch shift
    index_rate: float = 0.5
    f0_method: str = "rmvpe"
    protect: float = 0.33
    index_path: Optional[str] = None
    return_b64: bool = False

class MusicGenerateParams(BaseModel):
    prompt: str = ""
    lyrics: Optional[str] = None
    audio_duration: float = 30.0
    num_inference_steps: int = 50
    guidance_scale: float = 7.0
    shift: float = 3.0
    vocal_language: str = "en"
    bpm: Optional[int] = None
    keyscale: Optional[str] = None
    timesignature: Optional[str] = None
    seed: Optional[int] = None
    format: str = "mp3"  # mp3 (320kbps, default) | wav | flac | ogg
    model: Optional[str] = None

class Yue2MusicParams(BaseModel):
    style: str = ""  # style/genre prompt, e.g. "funk, upbeat, horns, ..."
    lyrics: Optional[str] = None  # section-tagged lyrics ([Verse], [Chorus], ...)
    cot: str = "full"  # full (melody+chords) | melody | off
    seed: Optional[int] = None
    cfg_scale: Optional[float] = None  # semantic CFG, default 1.0 (1.01 for cot=off)
    abc: Optional[str] = None  # external ABC score (requires cot=melody/full)
    format: str = "mp3"  # mp3 (320kbps, default) | wav | flac | ogg
    model: Optional[str] = None


# Maps job type to its parameter validation schema
JOB_TYPE_PARAMS: dict[str, type[BaseModel]] = {
    "background-remove": BackgroundRemoveParams,
    "caption": CaptionParams,
    "query": QueryParams,
    "detect": DetectParams,
    "point": PointParams,
    "transcribe": TranscribeParams,
    "tts-custom": TTSCustomParams,
    "tts-clone": TTSCloneParams,
    "tts-design": TTSDesignParams,
    "tts-kokoro": TTSKokoroParams,
    "tts-breeze": TTSBreezeParams,
    "talking-head": TalkingHeadParams,
    "talking-head-sadtalker": TalkingHeadSadTalkerParams,
    "lipsync": LipsyncParams,
    "video-id-lora-encode": IDLoraEncodeParams,
    "video-id-lora": IDLoraParams,
    "video-generate": VideoGenerateParams,
    "ltx25-encode": LTX25EncodeParams,
    "ltx25-denoise1": LTX25Denoise1Params,
    "aesthetic-score": AestheticScoreParams,
    "reference-image-edit": ReferenceImageEditParams,
    "qwen-image": QwenImageParams,
    "qwen-image-heretic": QwenImageParams,
    "qwen-image-sglang": QwenImageParams,
    "qwen-image-turbo": QwenImageTurboParams,
    "iris-3b": Iris3BParams,
    "ming-image-design": MingImageDesignParams,
    "flux3-klein-bf16": Flux3KleinParams,
    "flux3-klein-fp8": Flux3KleinParams,
    "flux3-klein-nvfp4": Flux3KleinParams,
    "moss-image": MossImageParams,
    "p-h3-image-comfy": PH3ImageComfyParams,
    "minimax-h3-image": MiniMaxH3ImageParams,
    "minimax-h3-image-orbitquant-w4a8": MiniMaxH3ImageParams,
    "minimax-h3-image-sglang-mxfp8": MiniMaxH3ImageParams,
    "tts-voxtral": TTSVoxtralParams,
    "video-generate-h3": VideoGenerateH3Params,
    "video-generate-fast-h3": VideoGenerateH3Params,
    "lora-train": LoraTrainParams,
    "fine-tune": FineTuneParams,
    "embed-text": EmbedTextParams,
    "demucs": DemucsParams,
    "vocal-stem": VocalStemParams,
    "rvc-train": RvcTrainParams,
    "voice-fit": VoiceFitParams,
    "rvc-convert": RvcConvertParams,
    "music-generate": MusicGenerateParams,
    "music-generate-yue2": Yue2MusicParams,
    "photo-enhance": PhotoEnhanceParams,
    "image-to-3d": ImageTo3DParams,
    "routing-decide-train": RoutingDecideTrainParams,
    "nimble-score": NimbleScoreParams,
    "clef-score": ClefScoreParams,
    "clef-flash-score": ClefScoreParams,
    "qlabs-noise-train": QlabsNoiseTrainParams,
    "intentional-moe-experiment": IntentionalMoEExperimentParams,
    "mini-agi-read": MiniAgiReadParams,
    "voice-bench-moshi": VoiceBenchParams,
    "voice-bench-kyutai": VoiceBenchParams,
    "voice-bench-minicpmo": VoiceBenchParams,
}
