import copy
import logging
from collections.abc import Iterator
from functools import partial
from typing import Any

import numpy as np
import torch
from whisperx import alignment as whisperx_alignment
from whisperx.vads import Silero

logger = logging.getLogger(__name__)

_SAMPLE_RATE = 16000
_VAD_WINDOW = 512
_VAD_CONTEXT = 64
_VAD_BATCH = 4096


def _lstm_from_cell(cell: Any) -> torch.nn.LSTM:
    hidden, features = cell.weight_hh.shape[1], cell.weight_ih.shape[1]
    lstm = torch.nn.LSTM(features, hidden)
    lstm.load_state_dict(
        {
            "weight_ih_l0": cell.weight_ih,
            "weight_hh_l0": cell.weight_hh,
            "bias_ih_l0": cell.bias_ih,
            "bias_hh_l0": cell.bias_hh,
        }
    )
    return lstm


def _speech_probabilities(network: Any, waveform: Any) -> torch.Tensor:
    samples = torch.as_tensor(waveform, dtype=torch.float32).flatten()
    count = -(-len(samples) // _VAD_WINDOW)
    padding = (_VAD_CONTEXT, count * _VAD_WINDOW - len(samples))
    windows = torch.nn.functional.pad(samples, padding).unfold(
        0, _VAD_CONTEXT + _VAD_WINDOW, _VAD_WINDOW
    )
    probabilities = []
    state = None
    with torch.inference_mode():
        lstm = _lstm_from_cell(network.decoder.rnn)
        for batch in windows.split(_VAD_BATCH):
            features = network.encoder(network.run_extractors(batch)).squeeze(-1)
            hidden, state = lstm(features.unsqueeze(1), state)
            scores = network.decoder.decoder(hidden.squeeze(1).unsqueeze(-1))
            probabilities.append(scores.squeeze(1).mean(dim=1))
    return torch.cat(probabilities)


class _Replay:
    def __init__(self, probabilities: torch.Tensor) -> None:
        self._values: Iterator[torch.Tensor] = iter(probabilities)

    def reset_states(self) -> None:
        pass

    def __call__(self, chunk: torch.Tensor, sampling_rate: int) -> torch.Tensor:
        return next(self._values)


class BatchedSilero(Silero):
    def __init__(self, silero: Silero) -> None:
        self.__dict__.update(silero.__dict__)

    def __call__(self, audio: Any, **kwargs: Any) -> Any:
        replay = copy.copy(self)
        replay.vad_pipeline = _Replay(
            _speech_probabilities(self.vad_pipeline._model, audio["waveform"])
        )
        return Silero.__call__(replay, audio, **kwargs)


def _probe_signal() -> torch.Tensor:
    time = torch.arange(3 * _SAMPLE_RATE) / _SAMPLE_RATE
    voice = sum(torch.sin(2 * torch.pi * 140 * k * time) / k for k in range(1, 20))
    noise = torch.randn(len(time), generator=torch.Generator().manual_seed(0))
    return 0.1 * voice * (torch.sin(2 * torch.pi * 3 * time) > 0) + 0.01 * noise


def _matches_original(silero: Silero) -> bool:
    model, signal = silero.vad_pipeline, _probe_signal()
    padded = torch.nn.functional.pad(signal, (0, -len(signal) % _VAD_WINDOW))
    model.reset_states()
    with torch.inference_mode():
        original = torch.cat(
            [model(w, _SAMPLE_RATE).flatten() for w in padded.split(_VAD_WINDOW)]
        )
    model.reset_states()
    batched = _speech_probabilities(model._model, signal)
    return torch.allclose(batched, original, atol=1e-3, rtol=0)


def batch_silero(vad: Any) -> Any:
    if type(vad) is not Silero:
        return vad
    try:
        if _matches_original(vad):
            return BatchedSilero(vad)
        reason = "results differ from the original"
    except Exception as e:
        reason = repr(e)
    logger.warning("Batched Silero VAD disabled, using the slower original: %s", reason)
    return vad


def _forward_sharing_frames(
    model: Any, waveforms: torch.Tensor, weights: torch.Tensor | None = None
) -> torch.Tensor:
    if weights is None:
        return type(model).forward(model, waveforms)
    fresh = torch.ones(len(waveforms), dtype=torch.bool, device=waveforms.device)
    fresh[1:] = (waveforms[1:] != waveforms[:-1]).flatten(1).any(dim=1)
    frames = model.forward_frames(waveforms[fresh])
    return model.forward_embedding(frames[fresh.cumsum(0) - 1], weights=weights)


def share_embedding_frames(diarization: Any) -> None:
    try:
        model = diarization._embedding.model_
        speakers = len(diarization._segmentation.model.specifications.classes)
        if not (hasattr(model, "forward_frames") and hasattr(model, "resnet")):
            raise TypeError(f"unsupported embedding model {type(model).__name__}")
    except Exception as e:
        logger.warning("Shared speaker-embedding frames disabled: %r", e)
        return
    model.forward = partial(_forward_sharing_frames, model)
    diarization.embedding_batch_size *= speakers


def _get_trellis(
    emission: torch.Tensor, tokens: list[int], blank_id: int = 0
) -> torch.Tensor:
    scores = emission.numpy()
    stay, advance = scores[:, blank_id], scores[:, tokens]
    trellis = np.empty((len(scores) + 1, len(tokens) + 1), dtype=np.float32)
    trellis[0, 0] = 0
    trellis[1:, 0] = torch.cumsum(emission[:, blank_id], 0).numpy()
    trellis[0, -len(tokens) :] = -np.inf
    trellis[-len(tokens) :, 0] = np.inf
    for t in range(len(scores)):
        np.maximum(
            trellis[t, 1:] + stay[t],
            trellis[t, :-1] + advance[t],
            out=trellis[t + 1, 1:],
        )
    return torch.from_numpy(trellis)


def _backtrack(
    trellis: torch.Tensor, emission: torch.Tensor, tokens: list[int], blank_id: int = 0
) -> list[whisperx_alignment.Point] | None:
    grid, scores = trellis.numpy(), emission.numpy()
    stay, advance = scores[:, blank_id], scores[:, tokens]
    changed = grid[:-1, :-1] + advance > grid[:-1, 1:] + stay[:, None]
    token = len(tokens) - 1
    path: list[tuple[int, int, float]] = []
    for t in range(int(grid[:, -1].argmax()) - 1, -1, -1):
        if not changed[t, token]:
            path.append((token, t, stay[t]))
            continue
        path.append((token, t, advance[t, token]))
        token -= 1
        if token < 0:
            break
    else:
        return None
    path.reverse()
    probabilities = np.exp([score for _, _, score in path]).tolist()
    return [
        whisperx_alignment.Point(token, t, probability)
        for (token, t, _), probability in zip(path, probabilities, strict=True)
    ]


def install_fast_alignment() -> None:
    whisperx_alignment.get_trellis = _get_trellis
    whisperx_alignment.backtrack = _backtrack
