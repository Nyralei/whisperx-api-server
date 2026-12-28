import asyncio
import contextlib
import gc
import logging
import os
from asyncio import Lock
from collections import defaultdict
from typing import Any

import torch
from whisperx import alignment as whisperx_alignment
from whisperx import diarize as whisperx_diarize
from whisperx import transcribe as whisperx_transcribe
from whisperx.asr import FasterWhisperPipeline

from whisperx_api_server.dependencies import get_config
from whisperx_api_server.executors import await_to_completion, get_io_executor

from .whisperx_patches import batch_silero, share_embedding_frames

logger = logging.getLogger(__name__)


def _resolve_ct2_threads(configured: int, device: str) -> int:
    # User-specified value wins.
    if configured and configured > 0:
        return configured
    # CT2 treats 0 as "OMP_NUM_THREADS or hardcoded 4", so we pick explicitly.
    # CPU device: saturate the box. CUDA device: CT2 only needs a few CPU threads
    # for tokenization / mel-spec / beam bookkeeping; oversubscribing starves
    # PyTorch align/diarize threads.
    if device == "cpu":
        return os.cpu_count() or 4
    return 4


def _hashable_options(opts: Any) -> Any:
    if opts is None:
        return None
    if isinstance(opts, dict):
        return tuple(sorted((k, _hashable_options(v)) for k, v in opts.items()))
    if isinstance(opts, (list, tuple)):
        return tuple(_hashable_options(v) for v in opts)
    return opts


# caches
transcribe_pipeline_instances: dict[tuple[Any, ...], FasterWhisperPipeline] = {}
transcribe_pipeline_locks = defaultdict(Lock)
transcribe_in_use: defaultdict[tuple[Any, ...], int] = defaultdict(int)
align_model_instances: dict[str, dict[str, Any]] = {}
alignment_locks = defaultdict(Lock)
alignment_cache_mod_lock = Lock()
align_in_use: defaultdict[str, int] = defaultdict(int)
diarize_pipeline_instances: dict[str, whisperx_diarize.DiarizationPipeline] = {}
diarize_locks = defaultdict(Lock)
diarize_in_use: defaultdict[str, int] = defaultdict(int)


def align_cache_key_for(language_code: str) -> str:
    """Returns the cache key used in align_model_instances for the given language_code."""
    config = get_config()
    if "multilingual" in config.alignment.models:
        return "multilingual"
    return language_code


def acquire_align_model(language_code: str) -> None:
    align_in_use[align_cache_key_for(language_code)] += 1


def release_align_model(language_code: str) -> None:
    key = align_cache_key_for(language_code)
    if align_in_use[key] > 0:
        align_in_use[key] -= 1


def acquire_transcribe_pipeline(cache_key: tuple[Any, ...]) -> None:
    transcribe_in_use[cache_key] += 1


def release_transcribe_pipeline(cache_key: tuple[Any, ...]) -> None:
    if transcribe_in_use[cache_key] > 0:
        transcribe_in_use[cache_key] -= 1
    if transcribe_in_use[cache_key] == 0:
        transcribe_in_use.pop(cache_key, None)


def acquire_diarize_pipeline(model_name: str) -> None:
    diarize_in_use[model_name] += 1


def release_diarize_pipeline(model_name: str) -> None:
    if diarize_in_use[model_name] > 0:
        diarize_in_use[model_name] -= 1
    if diarize_in_use[model_name] == 0:
        diarize_in_use.pop(model_name, None)


def unload_model_object(model_obj: Any) -> None:
    """Move a model off GPU and free CUDA cache. Blocking — callers from the
    event loop should run this via `loop.run_in_executor(get_io_executor(), ...)`
    because `model.to("cpu")` and `torch.cuda.empty_cache()` synchronize CUDA.
    """
    if model_obj is None:
        return
    with contextlib.suppress(Exception):
        if hasattr(model_obj, "to"):
            model_obj.to("cpu")
        elif hasattr(model_obj, "model") and hasattr(model_obj.model, "to"):
            model_obj.model.to("cpu")
    del model_obj
    gc.collect()
    with contextlib.suppress(Exception):
        torch.cuda.empty_cache()


async def unload_model_object_async(model_obj: Any) -> None:
    """Async wrapper that offloads the blocking GPU teardown to the IO executor."""
    if model_obj is None:
        return
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(get_io_executor(), unload_model_object, model_obj)


def check_device() -> str:
    try:
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        logger.error("Could not determine device. Using 'cpu' instead.")
        return "cpu"


def determine_inference_device() -> str:
    config = get_config()
    inference_device = config.whisper.inference_device.value
    if inference_device == "auto":
        inference_device = check_device()
    return inference_device


async def _get_or_init_model(
    key: Any,
    cache_dict: dict[Any, Any],
    lock_dict: dict[Any, Lock],
    init_func,
    log_reuse: str = "Reusing cached model instance for {key}",
    log_init: str = "Initializing model: {key}",
) -> Any:
    if key in cache_dict:
        logger.info(log_reuse.format(key=key))
        return cache_dict[key]

    async def _init_once() -> Any:
        async with lock_dict[key]:
            if key in cache_dict:
                return cache_dict[key]
            try:
                logger.info(log_init.format(key=key))
                instance = await init_func()
            except Exception as e:
                logger.error("Failed to initialize model %s: %s", key, e)
                raise
            cache_dict[key] = instance
            return instance

    return await await_to_completion(asyncio.ensure_future(_init_once()))


async def load_transcribe_pipeline(model_name: str) -> FasterWhisperPipeline:
    config = get_config()
    inference_device = determine_inference_device()
    compute_type = config.whisper.compute_type.value
    vad_method = getattr(config.whisper.vad_method, "value", config.whisper.vad_method)
    cache_key = (
        model_name,
        inference_device,
        compute_type,
        vad_method,
        config.whisper.vad_model,
        _hashable_options(config.whisper.vad_options),
    )
    pipeline_opts = {
        "suppress_numerals": True,
        "temperatures": 0.0,
        "word_timestamps": False,
        "initial_prompt": None,
        "hotwords": None,
    }

    def _create_pipeline():
        pipeline = whisperx_transcribe.load_model(
            whisper_arch=model_name,
            device=inference_device,
            device_index=config.whisper.device_index,
            compute_type=compute_type,
            language=None,
            asr_options=pipeline_opts,
            vad_model=config.whisper.vad_model,
            vad_method=config.whisper.vad_method,
            vad_options=config.whisper.vad_options,
            download_root=config.whisper.download_root,
            local_files_only=config.whisper.local_files_only,
            threads=_resolve_ct2_threads(config.whisper.cpu_threads, inference_device),
            use_auth_token=config.hf_token,
        )
        pipeline.vad_model = batch_silero(pipeline.vad_model)
        return pipeline

    loop = asyncio.get_running_loop()
    if not config.whisper.cache:
        logger.info("Initializing transcribe pipeline without cache: %s", cache_key)
        pipeline = await await_to_completion(
            loop.run_in_executor(get_io_executor(), _create_pipeline)
        )
        pipeline._transcribe_lock = asyncio.Lock()
        pipeline._cache_key = None  # uncached: unload-time refcount doesn't apply
        return pipeline

    pipeline = await _get_or_init_model(
        key=cache_key,
        cache_dict=transcribe_pipeline_instances,
        lock_dict=transcribe_pipeline_locks,
        init_func=lambda: loop.run_in_executor(get_io_executor(), _create_pipeline),
        log_reuse="Reusing cached transcribe pipeline: {key}",
        log_init="Initializing transcribe pipeline: {key}",
    )
    pipeline._transcribe_lock = transcribe_pipeline_locks[cache_key]
    pipeline._cache_key = cache_key
    return pipeline


async def _cleanup_alignment_cache_whitelist(keep_key: str | None = None) -> None:
    config = get_config()
    whitelist = config.alignment.whitelist
    if not whitelist:
        return
    async with alignment_cache_mod_lock:
        keys_to_remove = [
            k
            for k in align_model_instances
            if k not in whitelist and k != keep_key and align_in_use[k] == 0
        ]
        for key in keys_to_remove:
            logger.info("Unloading alignment model for %s (not in whitelist).", key)
            align_model_data = align_model_instances.pop(key, None)
            # Drop the per-key lock so the defaultdict doesn't grow unbounded
            # over the process lifetime as languages come and go.
            alignment_locks.pop(key, None)
            align_in_use.pop(key, None)
            if align_model_data:
                await unload_model_object_async(align_model_data.get("model"))
                del align_model_data


async def load_align_model(
    language_code: str,
    model_name: str | None = None,
    model_dir: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    config = get_config()
    inference_device = determine_inference_device()
    selected_model_name = model_name
    if "multilingual" in config.alignment.models:
        selected_model_name = config.alignment.models["multilingual"]
        logger.info(
            "Overriding with 'multilingual' alignment model: %s", selected_model_name
        )
    elif language_code in config.alignment.models:
        selected_model_name = config.alignment.models[language_code]
        logger.info(
            "Using configured alignment model for '%s': %s",
            language_code,
            selected_model_name,
        )

    if (
        selected_model_name is not None
        and selected_model_name == config.alignment.models.get("multilingual")
    ):
        cache_key = "multilingual"
    else:
        cache_key = language_code

    await _cleanup_alignment_cache_whitelist(keep_key=cache_key)

    logger.debug("config.alignment.models = %s", config.alignment.models)
    logger.debug(
        "Incoming language_code = %s, model_name param = %s", language_code, model_name
    )

    async def _init_alignment() -> tuple[Any, dict[str, Any]]:
        loop = asyncio.get_running_loop()
        return await await_to_completion(
            loop.run_in_executor(
                get_io_executor(),
                lambda: whisperx_alignment.load_align_model(
                    language_code=language_code,
                    device=inference_device,
                    model_name=selected_model_name,
                    model_dir=model_dir,
                    model_cache_only=config.alignment.local_files_only,
                ),
            )
        )

    if not config.alignment.cache:
        logger.info("Initializing alignment model without cache: %s", cache_key)
        return await _init_alignment()

    async def _init_wrapper() -> dict[str, Any]:
        model, metadata = await _init_alignment()
        return {"model": model, "metadata": metadata}

    model_data = await _get_or_init_model(
        key=cache_key,
        cache_dict=align_model_instances,
        lock_dict=alignment_locks,
        init_func=_init_wrapper,
        log_reuse="Reusing cached alignment model for: {key}",
        log_init="Initializing alignment model for: {key}",
    )
    return model_data["model"], model_data["metadata"]


async def load_diarize_pipeline(
    model_name: str,
) -> whisperx_diarize.DiarizationPipeline:
    config = get_config()
    inference_device = determine_inference_device()

    def _init_diarization():
        logger.info("Loading diarization pipeline: %s", model_name)
        pipeline = whisperx_diarize.DiarizationPipeline(
            model_name=model_name,
            token=config.hf_token,
            device=inference_device,
        )
        share_embedding_frames(pipeline.model)
        return pipeline

    loop = asyncio.get_running_loop()
    if not config.diarization.cache:
        logger.info("Initializing diarization model without cache: %s", model_name)
        return await await_to_completion(
            loop.run_in_executor(get_io_executor(), _init_diarization)
        )

    diarize_model = await _get_or_init_model(
        key=model_name,
        cache_dict=diarize_pipeline_instances,
        lock_dict=diarize_locks,
        init_func=lambda: loop.run_in_executor(get_io_executor(), _init_diarization),
        log_reuse="Reusing cached diarization model for: {key}",
        log_init="Initializing diarization model: {key}",
    )
    return diarize_model
