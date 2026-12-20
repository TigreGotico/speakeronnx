"""Sortformer diarizer: streaming loop, cache compression, segments. No model download."""
import math

import numpy as np
import pytest

from speakeronnx import diarizer
from speakeronnx.diarizer import (
    FRAME_SECONDS,
    N_MELS,
    SortformerDiarizer,
    StreamingConfig,
    compress_spkcache,
    load_diarizer,
    log_mel,
    segments_from_activity,
)

SMALL = StreamingConfig(chunk_len=1, right_context=1, fifo_len=1, update_period=1, spkcache_len=16)


class FakeStep:
    """Numpy stand-in for the step graph.

    It pools 8 feature frames into one embedding (first 4 of 512 dims = the mean
    of feature dims 0..3) and predicts voice k = embedding dim k, per frame.
    """

    def __init__(self):
        self.calls = []
        self.caches = []

    def run(self, names, feeds):
        chunk, spk, fifo = (feeds[k][0] for k in ("chunk", "spkcache", "fifo"))
        assert feeds["chunk_lengths"][0] == len(chunk)
        assert feeds["spkcache_lengths"][0] == len(spk) and feeds["fifo_lengths"][0] == len(fifo)
        self.calls.append((len(chunk), len(spk), len(fifo)))
        self.caches.append(spk.copy())
        n_enc = -(-len(chunk) // 8)
        padded = np.zeros((n_enc * 8, N_MELS), dtype=np.float32)
        padded[:len(chunk)] = chunk
        embs = np.tile(padded.reshape(n_enc, 8, N_MELS).mean(axis=1), (1, 4))
        preds = np.concatenate([spk, fifo, embs])[:, :4]
        return [preds[None], embs[None], np.array([n_enc], dtype=np.int64)]


def feats_of(n):
    return np.random.default_rng(0).uniform(0.1, 0.9, (n, N_MELS)).astype(np.float32)


def pooled_means(feats):
    n_enc = -(-len(feats) // 8)
    padded = np.zeros((n_enc * 8, feats.shape[1]), dtype=np.float32)
    padded[:len(feats)] = feats
    return padded.reshape(n_enc, 8, -1)[:, :, :4].mean(axis=1)


def test_the_step_graph_gets_the_cache_and_fifo_of_the_hand_counted_schedule():
    feats = feats_of(192)  # 24 chunks of one 80 ms frame
    step = FakeStep()
    activity = SortformerDiarizer(step, SMALL).activity_from_features(feats)

    # Chunk 1 has no left context and 8 right frames; the last chunk has no right frames.
    chunk_frames = [16] + [24] * 22 + [16]
    # The FIFO holds 1 frame from chunk 2 on. From chunk 3 on a frame moves to the
    # cache each step. The cache holds 16 frames, so it stops growing there.
    cache = [min(max(i - 2, 0), 16) for i in range(1, 25)]
    fifo = [0] + [1] * 23
    assert step.calls == list(zip(chunk_frames, cache, fifo))
    assert activity.shape == (24, 4)
    np.testing.assert_allclose(activity, pooled_means(feats), rtol=1e-6)


def test_frames_leave_the_fifo_into_the_cache_in_time_order():
    feats = feats_of(192)
    step = FakeStep()
    SortformerDiarizer(step, SMALL).activity_from_features(feats)
    embs = np.tile(feats.reshape(24, 8, N_MELS).mean(axis=1), (1, 4))  # chunk i embedding = pooled block i
    for n_calls, n_frames in ((4, 2), (5, 3), (10, 8)):
        np.testing.assert_allclose(step.caches[n_calls - 1], embs[:n_frames], rtol=1e-6)


def test_a_length_that_is_not_a_multiple_of_8_keeps_ceil_frames():
    feats = feats_of(100)
    step = FakeStep()
    activity = SortformerDiarizer(step, SMALL).activity_from_features(feats)
    assert activity.shape == (math.ceil(100 / 8), 4) == (13, 4)
    assert step.calls[-1] == (12, 11, 1)  # feats 88..100: 8 left, 4 new, no right
    np.testing.assert_allclose(activity, pooled_means(feats), rtol=1e-6)


def test_the_offline_setting_runs_one_step_for_a_short_recording():
    feats = feats_of(400)
    step = FakeStep()
    activity = SortformerDiarizer(step).activity_from_features(feats)
    assert step.calls == [(400, 0, 0)]
    np.testing.assert_allclose(activity, pooled_means(feats), rtol=1e-6)


def test_activity_resamples_an_array_and_reports_the_frame_length():
    audio = np.sin(np.arange(8000) * 0.3).astype(np.float32)  # 1 s at 8 kHz
    result, frame_seconds = SortformerDiarizer(FakeStep(), SMALL).activity(audio, sample_rate=8000)
    assert frame_seconds == 0.08 == FRAME_SECONDS
    assert result.shape == (math.ceil(100 / 8), 4)  # 1 s = 100 feature frames


def test_compress_keeps_the_best_frame_of_each_voice_and_fills_the_rest_with_silence():
    preds = np.zeros((20, 4), dtype=np.float32)
    preds[:5, 0] = [0.9, 0.8, 0.7, 0.6, 0.95]  # one voice, alone: score log(2p)
    emb = np.arange(20, dtype=np.float32)[:, None] * np.ones((1, 3), dtype=np.float32)
    mean_sil = np.array([-1, -2, -3], dtype=np.float32)

    cache, cache_preds = compress_spkcache(emb, preds, mean_sil, spkcache_len=16)

    # 5 scored frames, 12 silence slots (3 per voice): the 16 slots drop the lowest score (frame 3).
    np.testing.assert_array_equal(cache[:4, 0], [0, 1, 2, 4])
    np.testing.assert_array_equal(cache[4:], np.tile(mean_sil, (12, 1)))
    np.testing.assert_array_equal(cache_preds[:4], preds[[0, 1, 2, 4]])
    assert not cache_preds[4:].any()


class CacheReadingStep(FakeStep):
    """A fake whose predictions read the speaker cache, as the real graph does.

    A cache row is speech of one voice (the largest of its first 4 dims), with a
    probability that the current chunk sets, so it changes at each step. The
    chunk rows add the mean of the cache. ``fresh`` holds the cache predictions
    of each call.
    """

    def __init__(self):
        super().__init__()
        self.fresh = []

    def run(self, names, feeds):
        preds, embs, n_enc = super().run(names, feeds)
        chunk, spk = feeds["chunk"][0], feeds["spkcache"][0]
        preds = preds[0].copy()
        n_spk = len(spk)
        preds[:n_spk] = 0.0
        preds[np.arange(n_spk), spk[:, :4].argmax(axis=1)] = 0.55 + 0.4 * chunk[:, 4].mean()
        if n_spk:
            preds[n_spk:] += 0.1 * spk[:, :4].mean(axis=0)
        self.fresh.append(preds[:n_spk].copy())
        return [preds[None], embs, n_enc]


def test_the_cache_predictions_are_fresh_until_the_first_compression(monkeypatch):
    # NeMo's streaming_update gives the first compression the predictions of
    # the current step for the cache rows, and later compressions the
    # predictions that the compression before kept.
    step = CacheReadingStep()
    seen = []

    def spy(emb, preds, mean_sil, spkcache_len):
        cache, cache_preds = compress_spkcache(emb, preds, mean_sil, spkcache_len)
        seen.append((len(step.fresh), preds.copy(), cache_preds))
        return cache, cache_preds

    monkeypatch.setattr(diarizer, "compress_spkcache", spy)
    cfg = StreamingConfig(chunk_len=2, right_context=0, fifo_len=4, update_period=4, spkcache_len=16)
    SortformerDiarizer(step, cfg).activity_from_features(feats_of(240))

    # 4 frames move to the cache at calls 3, 5, 7 and 9; call 11 brings it to 20 > 16.
    assert [call for call, _, _ in seen] == [11, 13, 15]
    call, first_input, first_kept = seen[0]
    np.testing.assert_array_equal(first_input[:16], step.fresh[call - 1])
    assert first_kept.max() > 0.5  # the compression kept speech frames
    _, second_input, _ = seen[1]
    np.testing.assert_array_equal(second_input[:16], first_kept)
    assert not np.array_equal(second_input[:16], step.fresh[seen[1][0] - 1])


@pytest.mark.parametrize("field, value", [
    ("chunk_len", 0), ("chunk_len", -3), ("chunk_len", 2.5), ("chunk_len", True),
    ("update_period", 0), ("right_context", -1), ("fifo_len", -1), ("spkcache_len", 15),
])
def test_streaming_config_refuses_sizes_below_the_nemo_limits(field, value):
    with pytest.raises(ValueError, match=field):
        StreamingConfig(**{field: value})


def test_streaming_config_accepts_the_smallest_valid_sizes():
    cfg = StreamingConfig(chunk_len=1, right_context=0, fifo_len=0, update_period=1, spkcache_len=16)
    assert cfg.spkcache_len == 16


def test_gap_and_turn_limits_that_are_a_multiple_of_80_ms_are_exact():
    a = np.zeros((40, 4), dtype=np.float32)
    a[0:3, 0] = 0.9           # 3 frames, a gap of 7 frames = 0.56 s, then 4 frames
    a[10:14, 0] = 0.9
    a[20:27, 1] = 0.9         # 7 frames = 0.56 s
    # A gap of exactly min_gap stays open, and a turn of exactly min_turn stays.
    assert segments_from_activity(a, min_gap=0.56, min_turn=0.56) == [(1.6, 2.16, 1)]
    assert segments_from_activity(a, min_gap=0.56, min_turn=0.24) == [
        (0.0, 0.24, 0), (0.8, 1.12, 0), (1.6, 2.16, 1)]
    assert segments_from_activity(a, min_gap=0.57, min_turn=0.24) == [
        (0.0, 1.12, 0), (1.6, 2.16, 1)]
    assert segments_from_activity(a, min_gap=0.56, min_turn=0.57) == []


def activity_matrix():
    a = np.zeros((40, 4), dtype=np.float32)
    a[2:10, 0] = 0.9
    a[10, 0] = 0.5            # equal to the threshold: not speech
    a[0:4, 1] = 0.9           # gap of 3 frames (0.24 s), then 2 frames
    a[7:9, 1] = 0.9
    a[0:4, 2] = 0.9           # gap of 4 frames (0.32 s)
    a[8:12, 2] = 0.9
    a[20:23, 3] = 0.9         # 3 frames = 0.24 s
    a[30:34, 3] = 0.9         # 4 frames = 0.32 s
    return a


def test_segments_close_short_gaps_drop_short_turns_and_apply_the_threshold():
    assert segments_from_activity(activity_matrix()) == [
        (0.0, 0.32, 2),   # the 4-frame gap stays open
        (0.0, 0.72, 1),   # frames 0..8, the 3-frame gap is closed
        (0.16, 0.8, 0),   # frames 2..9, the 0.5 frame is not speech
        (0.64, 0.96, 2),
        (2.4, 2.72, 3),   # the 0.24 s turn at frame 20 is dropped
    ]


def test_segments_follow_the_gap_and_turn_options():
    out = segments_from_activity(activity_matrix(), threshold=0.4, min_gap=0.4, min_turn=0.2)
    assert out == [
        (0.0, 0.72, 1),
        (0.0, 0.96, 2),   # the 0.32 s gap is below 0.4 s
        (0.16, 0.88, 0),  # 0.5 > 0.4: frame 10 is speech now
        (1.6, 1.84, 3),   # 3 frames = 0.24 s is above 0.2 s
        (2.4, 2.72, 3),
    ]


def test_a_silent_signal_has_the_log_of_the_guard_in_every_cell():
    feats = log_mel(np.zeros(16000, dtype=np.float32))
    assert feats.shape == (100, 128)
    np.testing.assert_allclose(feats, -24 * math.log(2), rtol=1e-6)
    assert log_mel(np.zeros(159, dtype=np.float32)).shape == (0, 128)


def test_a_constant_signal_gives_the_mel_of_its_pre_emphasised_window():
    feats = log_mel(np.ones(8000, dtype=np.float32))
    # After pre-emphasis the signal is 1 at sample 0 and 1 - 0.97 afterwards. Frame 10
    # covers samples 1344..1856 with a window of 400 samples in the middle 512.
    window = np.zeros(512)
    window[56:456] = np.hanning(400)
    power = np.abs(np.fft.rfft(window * (1 - 0.97))) ** 2
    expected = np.log(diarizer._FILTERBANK.astype(np.float64) @ power + 2 ** -24)
    np.testing.assert_allclose(feats[10], expected, atol=2e-4)


def test_the_filterbank_has_unit_area_triangles():
    bank = diarizer._FILTERBANK
    assert bank.shape == (128, 257) and bank.min() >= 0
    area = bank.sum(axis=1) * (8000 / 256)  # sum over bins times the bin width in Hz
    np.testing.assert_allclose(area[80:], 1.0, rtol=0.05)


def test_the_mel_scale_is_slaney():
    hz = np.array([0.0, 1000.0, 6400.0])
    np.testing.assert_allclose(diarizer._hz_to_mel(hz), [0.0, 15.0, 42.0])
    np.testing.assert_allclose(diarizer._mel_to_hz(np.array([0.0, 15.0, 42.0])), hz)


def test_load_diarizer_names_the_missing_hub_repo():
    with pytest.raises(RuntimeError, match="OpenVoiceOS-Model-Exports/sortformer-onnx"):
        load_diarizer("sortformer-4spk-v2")
    with pytest.raises(KeyError):
        load_diarizer("nemotron-3-diarization")


def test_load_diarizer_downloads_the_pinned_file(monkeypatch):
    seen = {}
    monkeypatch.setattr(diarizer, "_HF_REVISION", "a" * 40)
    monkeypatch.setattr(diarizer, "hf_hub_download", lambda **kw: seen.update(kw) or "/fake.onnx")
    monkeypatch.setattr(SortformerDiarizer, "from_path", classmethod(lambda cls, path, *a: path))
    assert load_diarizer() == "/fake.onnx"
    assert seen == {"repo_id": "OpenVoiceOS-Model-Exports/sortformer-onnx",
                    "filename": "diar_streaming_sortformer_4spk-v2.onnx", "revision": "a" * 40}
