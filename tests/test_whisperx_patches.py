import logging
from types import SimpleNamespace

import pytest

pytest.importorskip("whisperx")

import torch
from whisperx import alignment
from whisperx.vads import Silero

from whisperx_api_server.backends import whisperx_patches as patches

original_get_trellis = alignment.get_trellis
original_backtrack = alignment.backtrack


def _alignment_case(seed):
    generator = torch.Generator().manual_seed(seed)

    def pick(low, high):
        return int(torch.randint(low, high, (1,), generator=generator))

    frames, letters, vocabulary = pick(1, 200), pick(1, 70), pick(5, 40)
    noise = torch.randn(frames, vocabulary, generator=generator) * 4
    tokens = torch.randint(0, vocabulary, (letters,), generator=generator).tolist()
    return torch.log_softmax(noise, -1), tokens, pick(0, vocabulary)


@pytest.mark.parametrize("seed", range(40))
def test_alignment_search_matches_whisperx(seed):
    emission, tokens, blank = _alignment_case(seed)

    trellis = patches._get_trellis(emission, tokens, blank)
    path = patches._backtrack(trellis, emission, tokens, blank)

    assert torch.equal(trellis, original_get_trellis(emission, tokens, blank))
    expected = original_backtrack(trellis, emission, tokens, blank)
    if expected is None or path is None:
        assert path is expected
        return
    assert [(p.token_index, p.time_index) for p in path] == [
        (p.token_index, p.time_index) for p in expected
    ]
    assert [p.score for p in path] == pytest.approx([p.score for p in expected])


class _Embedding(torch.nn.Module):
    resnet = None

    def __init__(self):
        super().__init__()
        self.windows = 0

    def forward_frames(self, waveforms):
        self.windows += len(waveforms)
        return waveforms * 2

    def forward_embedding(self, frames, weights=None):
        return (frames.squeeze(1) * weights).sum(dim=1, keepdim=True)

    def forward(self, waveforms, weights=None):
        weights = torch.ones(len(waveforms), 1) if weights is None else weights
        return self.forward_embedding(self.forward_frames(waveforms), weights)


def _diarization(model):
    specifications = SimpleNamespace(classes=["a", "b", "c"])
    return SimpleNamespace(
        _embedding=SimpleNamespace(model_=model),
        _segmentation=SimpleNamespace(
            model=SimpleNamespace(specifications=specifications)
        ),
        embedding_batch_size=32,
    )


def test_each_window_goes_through_the_network_once():
    model = _Embedding()
    diarization = _diarization(model)
    windows = torch.randn(4, 1, 50).repeat_interleave(3, dim=0)[1:]
    weights = torch.rand(11, 50)
    expected = model(windows, weights=weights)
    model.windows = 0

    patches.share_embedding_frames(diarization)

    assert torch.equal(model(windows, weights=weights), expected)
    assert model.windows == 4
    assert diarization.embedding_batch_size == 96
    assert torch.equal(model(windows), _Embedding()(windows))


def test_unsupported_embedding_model_is_left_alone(caplog):
    model = torch.nn.Identity()
    diarization = _diarization(model)
    with caplog.at_level(logging.WARNING):
        patches.share_embedding_frames(diarization)
    assert "forward" not in vars(model)
    assert diarization.embedding_batch_size == 32
    assert "Identity" in caplog.text


def _silero(model):
    silero = Silero.__new__(Silero)
    silero.vad_pipeline = model
    return silero


def test_unknown_silero_version_falls_back(caplog):
    def model(window, sampling_rate):
        return torch.zeros(1, 1)

    model.reset_states = lambda: None
    model._model = SimpleNamespace()
    silero = _silero(model)
    with caplog.at_level(logging.WARNING):
        assert patches.batch_silero(silero) is silero
    assert "Batched Silero VAD disabled" in caplog.text


def test_other_vad_is_left_alone():
    vad = object()
    assert patches.batch_silero(vad) is vad


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(576, 8)

    def forward(self, windows):
        return self.layer(windows).unsqueeze(-1)


class _Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _Encoder()
        self.decoder = torch.nn.Module()
        self.decoder.rnn = torch.nn.LSTMCell(8, 8)
        self.decoder.decoder = torch.nn.Sequential(
            torch.nn.Conv1d(8, 1, 1), torch.nn.Sigmoid()
        )

    def run_extractors(self, windows):
        return windows


class _StreamingModel:
    def __init__(self):
        torch.manual_seed(0)
        self._model = _Network()
        self.reset_states()

    def reset_states(self):
        self.context, self.state = torch.zeros(1, 64), None

    def __call__(self, window, sampling_rate):
        window = torch.cat([self.context, window.reshape(1, -1)], dim=1)
        self.context = window[:, -64:]
        features = self._model.encoder(window).squeeze(-1)
        self.state = self._model.decoder.rnn(features, self.state)
        return self._model.decoder.decoder(self.state[0].unsqueeze(-1)).reshape(1, 1)


@pytest.mark.parametrize("samples", [100, 512, 5000, 40000])
def test_batched_probabilities_match_one_window_at_a_time(samples, monkeypatch):
    monkeypatch.setattr(patches, "_VAD_BATCH", 7)
    model = _StreamingModel()
    waveform = torch.randn(samples, generator=torch.Generator().manual_seed(1))
    padded = torch.nn.functional.pad(waveform, (0, -samples % 512))
    with torch.inference_mode():
        expected = [model(window, 16000).item() for window in padded.split(512)]

    actual = patches._speech_probabilities(model._model, waveform.numpy())

    assert actual.tolist() == pytest.approx(expected, abs=1e-5)


def test_batched_silero_keeps_silero_segmentation():
    seen = {}

    def get_speech_timestamps(waveform, model, sampling_rate, **options):
        model.reset_states()
        windows = -(-len(waveform) // 512)
        seen["values"] = [model(None, sampling_rate).item() for _ in range(windows)]
        seen["options"] = options
        return [{"start": 0, "end": len(waveform)}]

    silero = _silero(_StreamingModel())
    silero.get_speech_timestamps = get_speech_timestamps
    silero.vad_onset, silero.chunk_size = 0.5, 30

    batched = patches.batch_silero(silero)
    waveform = torch.randn(16000).numpy()
    segments = batched({"waveform": waveform, "sample_rate": 16000})

    assert type(batched) is patches.BatchedSilero
    assert [(s.start, s.end) for s in segments] == [(0.0, 1.0)]
    assert len(seen["values"]) == 32
    assert seen["options"] == {"max_speech_duration_s": 30, "threshold": 0.5}
