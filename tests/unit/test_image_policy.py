"""Fail-closed still-image owner policy tests."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from textwrap import dedent

import pytest

from arbiter.image_policy import (
    REFERENCE_IMAGE_EDIT_MODEL,
    STILL_IMAGE_DISABLED_MESSAGE,
    StillImageGenerationDisabled,
    is_disabled_still_image_model,
)


def test_reference_image_edit_is_the_only_still_image_exception():
    """The reference editor is allowed; the checkpoint it uses is still denied under any other id."""
    assert not is_disabled_still_image_model(REFERENCE_IMAGE_EDIT_MODEL)
    assert not is_disabled_still_image_model("Reference_Image_Edit")
    assert is_disabled_still_image_model("black-forest-labs/FLUX.2-klein-9B")
    assert is_disabled_still_image_model("flux2")
    assert is_disabled_still_image_model("reference-image-edit-lora")


def test_qwen_image_21_is_the_second_sanctioned_exception():
    """Owner decision 2026-09-21: the unified Qwen adapter is allowed under its
    exact id, and near-neighbour aliases (LoRA variants, renamed copies, the
    generic generator alias) all stay denied."""
    from arbiter.image_policy import QWEN_IMAGE_21_MODEL

    assert not is_disabled_still_image_model(QWEN_IMAGE_21_MODEL)
    assert not is_disabled_still_image_model("Qwen.Image.2.1")
    assert is_disabled_still_image_model("qwen-image-2.1-lora")
    assert is_disabled_still_image_model("Qwen/Image-Generator")
    assert is_disabled_still_image_model("Qwen/Qwen-Image-2.1")
    assert is_disabled_still_image_model("qwen-image-edit")


def test_qwen_image_21_sglang_is_the_fourth_sanctioned_exception():
    """Owner decision 2026-09-29: the SGLang runtime is allowed under its exact id only."""
    from arbiter.image_policy import QWEN_IMAGE_21_SGLANG_MODEL

    assert not is_disabled_still_image_model(QWEN_IMAGE_21_SGLANG_MODEL)
    assert is_disabled_still_image_model("qwen-image-2.1-sglang-lora")
    assert is_disabled_still_image_model("qwen-image-sglang")


def test_qwen_image_21_turbo_is_the_fifth_sanctioned_exception():
    """Owner decision 2026-10-10: the 8-step turbo checkpoint is allowed under its exact id only."""
    from arbiter.image_policy import QWEN_IMAGE_21_TURBO_MODEL

    assert not is_disabled_still_image_model(QWEN_IMAGE_21_TURBO_MODEL)
    assert not is_disabled_still_image_model("iris-3b")
    assert not is_disabled_still_image_model("ming-image-0.1-design")
    assert is_disabled_still_image_model("iris-3b-lora")
    assert is_disabled_still_image_model("ming-image-0.1-design-lora")
    assert not is_disabled_still_image_model("Qwen.Image.2.1.Turbo")
    assert is_disabled_still_image_model("qwen-image-2.1-turbo-lora")
    assert is_disabled_still_image_model("qwen-image-turbo")
    assert is_disabled_still_image_model("Qwen/Qwen-Image-2.1-Turbo")


def test_qwen_image_21_heretic_is_the_third_sanctioned_exception():
    """Owner decision 2026-09-22: the abliterated-text-encoder variant is
    allowed under its exact id only; every near-neighbour alias stays denied."""
    from arbiter.image_policy import QWEN_IMAGE_21_HERETIC_MODEL

    assert not is_disabled_still_image_model(QWEN_IMAGE_21_HERETIC_MODEL)
    assert not is_disabled_still_image_model("Qwen.Image.2.1.Heretic")
    assert is_disabled_still_image_model("qwen-image-2.1-heretic-lora")
    assert is_disabled_still_image_model("qwen-image-heretic")
    assert is_disabled_still_image_model("qwen-image-2.1-uncensored")


def test_moss_image_sft_is_the_eighth_sanctioned_exception():
    """Owner request 2026-10-17: the MOSS-Image-5B comparison adapter is allowed
    under its exact id only; the Base checkpoint, quantized community builds,
    LoRA variants and renamed copies all stay denied."""
    from arbiter.image_policy import MOSS_IMAGE_SFT_MODEL

    assert not is_disabled_still_image_model(MOSS_IMAGE_SFT_MODEL)
    assert not is_disabled_still_image_model("MOSS.Image.SFT")
    assert is_disabled_still_image_model("moss-image-sft-lora")
    assert is_disabled_still_image_model("moss-image")
    assert is_disabled_still_image_model("moss-image-base")
    assert is_disabled_still_image_model("OpenMOSS-Team/MOSS-Image-SFT")
    assert is_disabled_still_image_model("OpenMOSS-Team/MOSS-Image-Base")
    assert is_disabled_still_image_model("mossimage")


def test_reference_image_edit_requires_an_input_image(tmp_path):
    """No text-to-image path exists: a prompt without an image fails before any model call."""
    from arbiter.adapters.base import InferenceError
    from arbiter.adapters.reference_image_edit import ReferenceImageEditAdapter, fit_within

    adapter = ReferenceImageEditAdapter()
    adapter._pipe = object()  # type: ignore[assignment]  # never invoked on this path
    with pytest.raises(InferenceError, match="requires an input image"):
        adapter.infer({"prompt": "pro dslr"}, tmp_path, threading.Event())
    with pytest.raises(InferenceError, match="prompt is required"):
        adapter.infer({"image": "eA=="}, tmp_path, threading.Event())
    assert fit_within(1592, 1197) == (1536, 1152)
    assert fit_within(4000, 3000) == (1536, 1152)
    assert fit_within(1024, 768) == (1024, 768)


@pytest.mark.parametrize(
    "model_id",
    [
        "flux",
        "FLUX_2",
        "black-forest-labs/FLUX.1-schnell",
        "kontext-pro",
        "Tongyi-MAI/Z_Image_Turbo",
        "sdxl-lightning",
        "stable_diffusion-3",
        "pixart-sigma",
        "portrait-lora",
        "Qwen/Image-Generator",
    ],
)
def test_disabled_aliases(model_id):
    assert is_disabled_still_image_model(model_id)


@pytest.mark.parametrize(
    "model_id",
    ["birefnet", "ltx2", "ltx2-dev-denoise2-lora", "lora-train", "fine-tune", "moondream", "trellis2"],
)
def test_non_still_models_remain_allowed(model_id):
    assert not is_disabled_still_image_model(model_id)


@pytest.mark.parametrize(
    "model_id",
    [
        "flora",
        "floral",
        "florence-2",
        "llm:flora",
        "voice/flora-v2",
        "chloral-voice",
        "color-adjuster",
    ],
)
def test_lora_boundary_substrings_remain_allowed(model_id):
    assert not is_disabled_still_image_model(model_id)


@pytest.mark.parametrize(
    "model_id",
    [
        "portrait-lora",
        "portrait_lora",
        "LORA/portrait",
        "artist.LoRA.v2",
        "flux-lora",
    ],
)
def test_lora_tokens_remain_disabled(model_id):
    assert is_disabled_still_image_model(model_id)


@pytest.mark.parametrize(
    ("module_name", "class_name"),
    [
        ("arbiter.adapters.flux", "FluxSchnellAdapter"),
        ("arbiter.adapters.flux2", "Flux2KleinAdapter"),
        ("arbiter.adapters.z_image", "ZImageTurboAdapter"),
    ],
)
def test_retained_adapters_refuse_load_and_infer_before_framework_import(
    module_name, class_name, tmp_path
):
    module = __import__(module_name, fromlist=[class_name])
    adapter_class = getattr(module, class_name)

    class RenamedAdapter(adapter_class):
        model_id = "birefnet"

    adapter = RenamedAdapter()
    adapter.model_id = "birefnet"
    with pytest.raises(StillImageGenerationDisabled, match="actively disabled"):
        adapter.load()
    with pytest.raises(StillImageGenerationDisabled, match="actively disabled"):
        adapter.infer({}, tmp_path, threading.Event())


@pytest.mark.parametrize(
    ("module_name", "class_name"),
    [
        ("arbiter.adapters.flux", "FluxSchnellAdapter"),
        ("arbiter.adapters.z_image", "ZImageTurboAdapter"),
    ],
)
def test_retained_image_edit_helpers_refuse_direct_invocation(module_name, class_name):
    module = __import__(module_name, fromlist=[class_name])
    adapter = getattr(module, class_name)()
    adapter.model_id = "birefnet"
    with pytest.raises(StillImageGenerationDisabled, match="actively disabled"):
        adapter._get_img2img_pipe()


def test_adapter_package_import_is_clean_strict_and_complete():
    expected = [
        "aesthetic-scorer",
        "birefnet",
        "clef-flash-scorer",
        "clef-scorer",
        "composite",
        "demucs",
        "echomimic",
        "embed-text",
        "face-restore",
        "face-restore-codeformer",
        "fine-tune",
        "flux3-klein-bf16",
        "flux3-klein-fp8",
        "flux3-klein-nvfp4",
        "id-lora",
        "id-lora-encode",
        "insightface",
        "intentional-moe-experiment",
        "iris-3b",
        "latentsync",
        "lora-train",
        "ltx2",
        "ltx2-denoise1",
        "ltx2-denoise2",
        "ltx2-dev-denoise1",
        "ltx2-dev-denoise2",
        "ltx2-encode",
        "ltx25-denoise1",
        "ltx25-encode",
        "ming-image-0.1-design",
        "mini-agi",
        "minimax-fast-h3",
        "minimax-h3-image",
        "minimax-h3-image-orbitquant-w4a8",
        "minimax-h3-image-sglang-mxfp8",
        "minimax-h3-local",
        "moondream",
        "moss-image-sft",
        "music-generate",
        "nimble-scorer",
        "p-h3-image-comfy-w4a8",
        "photo-enhance",
        "qlabs-noise-train",
        "qwen-image-2.1",
        "qwen-image-2.1-heretic",
        "qwen-image-2.1-sglang",
        "qwen-image-2.1-turbo",
        "reference-image-edit",
        "routing-decide",
        "rvc-convert",
        "rvc-train",
        "sadtalker",
        "sonic",
        "trellis2",
        "tts-breeze",
        "tts-clone",
        "tts-custom",
        "tts-design",
        "tts-kokoro",
        "vocal-stem",
        "voice-bench-kyutai",
        "voice-bench-minicpmo",
        "voice-bench-moshi",
        "voice-fit",
        "wan-s2v",
        "whisper-large",
        "yue2",
    ]
    script = dedent(
        """
        import json
        import arbiter.adapters
        from arbiter.adapters.registry import list_registered
        print(json.dumps(list_registered()))
        """
    )
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    assert json.loads(proc.stdout) == expected


def test_direct_worker_invocation_refuses_before_adapter_startup():
    proc = subprocess.run(
        [sys.executable, "-m", "arbiter.worker_main", "flux2"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert STILL_IMAGE_DISABLED_MESSAGE in proc.stderr
