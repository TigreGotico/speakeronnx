"""Sortformer speaker diarization with onnxruntime and numpy, no torch.

The ONNX file holds one streaming step of NVIDIA's streaming Sortformer. The
mel front-end, the speaker-cache and FIFO update and the segment
post-processing run in numpy. The model gives at most 4 voices.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

from speakeronnx.embedder import load_audio

SAMPLE_RATE = 16000
FRAME_SECONDS = 0.08
SUBSAMPLING = 8
N_VOICES = 4
N_MELS = 128
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
PREEMPH = 0.97
LOG_GUARD = 2 ** -24
EMB_DIM = 512

# Constants of the speaker-cache update in NeMo's SortformerModules
LEFT_CONTEXT = 1
SIL_FRAMES_PER_VOICE = 3
PRED_SCORE_THRESHOLD = 0.25
SCORES_BOOST_LATEST = 0.05
SIL_THRESHOLD = 0.2
STRONG_BOOST_RATE = 0.75
WEAK_BOOST_RATE = 1.5
MIN_POS_SCORES_RATE = 0.5
MAX_INDEX = 99999

# The Hub repo with the exported step graphs is empty until the upload.
_HF_REPO = "OpenVoiceOS-Model-Exports/sortformer-onnx"
_HF_REVISION: str | None = None


@dataclass(frozen=True)
class DiarizerEntry:
    alias: str
    hf_file: str
    license: str


DIARIZER_REGISTRY = {
    "sortformer-4spk-v2": DiarizerEntry(
        alias="sortformer-4spk-v2",
        hf_file="diar_streaming_sortformer_4spk-v2.onnx",
        license="cc-by-4.0",
    ),
}


@dataclass(frozen=True)
class StreamingConfig:
    """Streaming settings in 80 ms frames. The default is the offline setting."""
    chunk_len: int = 340
    right_context: int = 40
    fifo_len: int = 40
    update_period: int = 300
    spkcache_len: int = 188

    def __post_init__(self):
        # The lower limits of NeMo's _check_streaming_parameters.
        minimum = {"chunk_len": 1, "right_context": 0, "fifo_len": 0, "update_period": 1,
                   "spkcache_len": (1 + SIL_FRAMES_PER_VOICE) * N_VOICES}
        for name, value in asdict(self).items():
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum[name]:
                raise ValueError(
                    f"{name} must be an integer of at least {minimum[name]}, got {value!r}")


DEFAULT_CONFIG = StreamingConfig()


# ---------------------------------------------------------------------------
# Mel front-end of the NeMo preprocessor of the model
# ---------------------------------------------------------------------------

def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    """Slaney mel scale: linear below 1 kHz, logarithmic above."""
    hz = np.asarray(hz, dtype=np.float64)
    mel = hz / (200.0 / 3)
    logstep = math.log(6.4) / 27.0
    above = hz >= 1000.0
    mel[above] = 15.0 + np.log(hz[above] / 1000.0) / logstep
    return mel


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    mel = np.asarray(mel, dtype=np.float64)
    hz = mel * (200.0 / 3)
    logstep = math.log(6.4) / 27.0
    above = mel >= 15.0
    hz[above] = 1000.0 * np.exp(logstep * (mel[above] - 15.0))
    return hz


def _slaney_filterbank() -> np.ndarray:
    """Area-normalised triangular filters, shape [N_MELS, N_FFT // 2 + 1]."""
    fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2, N_FFT // 2 + 1)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(np.array([0.0]))[0],
                                   _hz_to_mel(np.array([SAMPLE_RATE / 2]))[0], N_MELS + 2))
    ramps = edges[:, None] - fft_freqs[None, :]
    widths = np.diff(edges)
    lower = -ramps[:-2] / widths[:-1, None]
    upper = ramps[2:] / widths[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    weights *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    return weights.astype(np.float32)


_FILTERBANK = _slaney_filterbank()
# NeMo pads the 400-sample symmetric Hann window to the FFT size on both sides.
_WINDOW = np.zeros(N_FFT, dtype=np.float32)
_WINDOW[(N_FFT - WIN_LENGTH) // 2:(N_FFT + WIN_LENGTH) // 2] = np.hanning(WIN_LENGTH)
_MEL_BLOCK = 2048


def log_mel(audio: np.ndarray) -> np.ndarray:
    """Log-mel features [frames, N_MELS] of 16 kHz float32 audio.

    There are len(audio) // 160 frames. The signal gets pre-emphasis, then a
    centred STFT with zero padding, then the power spectrum, the Slaney
    filterbank and log(x + 2**-24). The features have no normalisation.
    """
    n_frames = len(audio) // HOP_LENGTH
    if n_frames == 0:
        return np.zeros((0, N_MELS), dtype=np.float32)
    audio = audio.astype(np.float32)
    emphasised = np.concatenate([audio[:1], audio[1:] - PREEMPH * audio[:-1]])
    padded = np.pad(emphasised, N_FFT // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP_LENGTH][:n_frames]
    out = np.empty((n_frames, N_MELS), dtype=np.float32)
    for start in range(0, n_frames, _MEL_BLOCK):
        spectrum = np.fft.rfft(frames[start:start + _MEL_BLOCK] * _WINDOW, axis=1)
        power = (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32)
        out[start:start + _MEL_BLOCK] = np.log(power @ _FILTERBANK.T + np.float32(LOG_GUARD))
    return out


# ---------------------------------------------------------------------------
# Speaker cache compression, ported from NeMo SortformerModules
# ---------------------------------------------------------------------------

def _boost_topk(scores: np.ndarray, n_boost: int, scale: float) -> None:
    """Add scale * log(2) to the n_boost highest scores of each voice, in place."""
    if n_boost == 0:
        return
    top = np.argpartition(-scores, n_boost - 1, axis=0)[:n_boost]
    for voice in range(scores.shape[1]):
        scores[top[:, voice], voice] += scale * math.log(2.0)


def compress_spkcache(emb, preds, mean_sil, spkcache_len):
    """Keep the spkcache_len most informative frames of emb [n, EMB_DIM].

    Returns (cache embeddings, cache predictions). Frames ordered by voice,
    and by time inside a voice. Slots with no speech get the mean silence
    embedding and zero predictions.
    """
    n_frames, n_voices = preds.shape
    per_voice = spkcache_len // n_voices - SIL_FRAMES_PER_VOICE
    strong = math.floor(per_voice * STRONG_BOOST_RATE)
    weak = math.floor(per_voice * WEAK_BOOST_RATE)
    min_pos = math.floor(per_voice * MIN_POS_SCORES_RATE)

    log_p = np.log(np.clip(preds, PRED_SCORE_THRESHOLD, None))
    log_not_p = np.log(np.clip(1.0 - preds, PRED_SCORE_THRESHOLD, None))
    scores = log_p - log_not_p + log_not_p.sum(axis=1, keepdims=True) - math.log(0.5)

    is_speech = preds > 0.5
    scores = np.where(is_speech, scores, -np.inf).astype(np.float32)
    is_pos = scores > 0
    drop = ~is_pos & is_speech & (is_pos.sum(axis=0, keepdims=True) >= min_pos)
    scores = np.where(drop, -np.inf, scores).astype(np.float32)

    scores[spkcache_len:] += SCORES_BOOST_LATEST
    _boost_topk(scores, strong, 2.0)
    _boost_topk(scores, weak, 1.0)
    scores = np.concatenate(
        [scores, np.full((SIL_FRAMES_PER_VOICE, n_voices), np.inf, dtype=np.float32)])

    n_padded = n_frames + SIL_FRAMES_PER_VOICE
    flat = scores.T.reshape(-1)
    top = np.argpartition(-flat, spkcache_len - 1)[:spkcache_len]
    top = np.where(flat[top] != -np.inf, top, MAX_INDEX)
    top.sort()
    disabled = top == MAX_INDEX
    top = top % n_padded
    disabled |= top >= n_frames
    top[disabled] = 0

    cache = np.where(disabled[:, None], mean_sil[None, :], emb[top])
    cache_preds = np.where(disabled[:, None], np.float32(0.0), preds[top])
    return cache.astype(np.float32), cache_preds.astype(np.float32)


class SortformerDiarizer:
    """Speaker diarization with the streaming Sortformer ONNX step graph.

    The model labels at most 4 voices. Voice numbers follow the order of first
    speech in the audio. A recording with more than 4 speakers gets the extra
    speakers merged into the 4 voices.

    Parameters
    ----------
    session:
        An ``onnxruntime.InferenceSession`` of the step graph.
    config:
        The streaming settings. The default is the offline setting, which
        outputs 27.2 s per step and reads about 30.5 s of features.
    """

    def __init__(self, session, config: StreamingConfig = DEFAULT_CONFIG):
        self._session = session
        self.config = config

    @classmethod
    def from_path(cls, path: str, config: StreamingConfig = DEFAULT_CONFIG,
                  providers: list[str] | None = None) -> SortformerDiarizer:
        session = ort.InferenceSession(path, providers=providers or ["CPUExecutionProvider"])
        return cls(session, config)

    def _step(self, chunk, spkcache, fifo):
        """Run the step graph; return (predictions, chunk embeddings), batch size 1."""
        one = lambda n: np.array([n], dtype=np.int64)
        preds, embs, _ = self._session.run(None, {
            "chunk": chunk[None], "chunk_lengths": one(len(chunk)),
            "spkcache": spkcache[None], "spkcache_lengths": one(len(spkcache)),
            "fifo": fifo[None], "fifo_lengths": one(len(fifo)),
        })
        return preds[0], embs[0]

    def activity(self, source: str | np.ndarray, sample_rate: int | None = None
                 ) -> tuple[np.ndarray, float]:
        """Speaker activity of a whole recording.

        Returns (activity, frame_seconds). activity is a float32 array
        [frames, 4] of sigmoid probabilities, one row per 80 ms. source is a
        WAV path, or an array at sample_rate (resampled to 16 kHz).
        """
        audio = load_audio(source, target_sr=SAMPLE_RATE, sample_rate=sample_rate)
        return self.activity_from_features(log_mel(audio)), FRAME_SECONDS

    def activity_from_features(self, feats: np.ndarray) -> np.ndarray:
        """The streaming loop over log-mel features [n, N_MELS]."""
        cfg = self.config
        n_feat = len(feats)
        spkcache = np.zeros((0, EMB_DIM), dtype=np.float32)
        fifo = np.zeros((0, EMB_DIM), dtype=np.float32)
        spkcache_preds = None
        spkcache_compressed = False
        mean_sil = np.zeros(EMB_DIM, dtype=np.float32)
        n_sil = 0
        outputs = [np.zeros((0, N_VOICES), dtype=np.float32)]
        start = end = 0
        while end < n_feat:
            left = min(LEFT_CONTEXT * SUBSAMPLING, start)
            end = min(start + cfg.chunk_len * SUBSAMPLING, n_feat)
            right = min(cfg.right_context * SUBSAMPLING, n_feat - end)
            chunk = feats[start - left:end + right]
            start = end

            preds, embs = self._step(chunk, spkcache, fifo)
            lc = round(left / SUBSAMPLING)
            rc = math.ceil(right / SUBSAMPLING)
            n_spk, n_fifo = len(spkcache), len(fifo)
            chunk_len = len(embs) - lc - rc
            base = n_spk + n_fifo + lc
            chunk_preds = preds[base:base + chunk_len]
            fifo = np.concatenate([fifo, embs[lc:lc + chunk_len]])
            fifo_preds = np.concatenate([preds[n_spk:n_spk + n_fifo], chunk_preds])

            if n_fifo + chunk_len > cfg.fifo_len:
                pop = max(cfg.update_period, chunk_len - cfg.fifo_len + n_fifo)
                pop = min(pop, n_fifo + chunk_len)
                pop_embs, pop_preds = fifo[:pop], fifo_preds[:pop]
                silent = pop_preds.sum(axis=1) < SIL_THRESHOLD
                if silent.any():
                    total = mean_sil * n_sil + (pop_embs * silent[:, None]).sum(axis=0)
                    n_sil += int(silent.sum())
                    mean_sil = (total / max(n_sil, 1)).astype(np.float32)
                fifo = fifo[pop:]
                spkcache = np.concatenate([spkcache, pop_embs])
                # As NeMo: until the first compression the cache predictions are the
                # ones of the current step, then the ones that the compression kept.
                kept = spkcache_preds if spkcache_compressed else preds[:n_spk]
                spkcache_preds = np.concatenate([kept, pop_preds])
                if len(spkcache) > cfg.spkcache_len:
                    spkcache, spkcache_preds = compress_spkcache(
                        spkcache, spkcache_preds, mean_sil, cfg.spkcache_len)
                    spkcache_compressed = True
            outputs.append(chunk_preds)
        return np.concatenate(outputs)[:math.ceil(n_feat / SUBSAMPLING)]

    def segments(self, source: str | np.ndarray, sample_rate: int | None = None,
                 threshold: float = 0.5, min_gap: float = 0.25, min_turn: float = 0.25
                 ) -> list[tuple[float, float, int]]:
        """Speaker turns as (start, end, voice) in seconds, sorted by start.

        See :func:`segments_from_activity`. The model gives at most 4 voices.
        """
        activity, _ = self.activity(source, sample_rate=sample_rate)
        return segments_from_activity(activity, threshold, min_gap, min_turn)


def segments_from_activity(activity: np.ndarray, threshold: float = 0.5,
                           min_gap: float = 0.25, min_turn: float = 0.25
                           ) -> list[tuple[float, float, int]]:
    """Turn an activity matrix [frames, voices] into (start, end, voice) tuples.

    A frame is speech when its activity is above threshold. A gap shorter
    than min_gap seconds inside a voice is closed. A turn shorter than
    min_turn seconds is dropped. Times are in seconds, rounded to 10 ms.
    """
    # Compare whole frames: a gap closes when it is shorter than gap_frames, and
    # a turn stays when it is at least turn_frames long. The rounding to 6 places
    # removes the float error when min_gap or min_turn is a multiple of 80 ms.
    gap_frames = math.ceil(round(min_gap / FRAME_SECONDS, 6))
    turn_frames = math.ceil(round(min_turn / FRAME_SECONDS, 6))
    active = activity > threshold
    turns = []
    for voice in range(active.shape[1]):
        edges = np.diff(np.concatenate([[0], active[:, voice].astype(np.int8), [0]]))
        merged: list[list[int]] = []
        for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            if merged and a - merged[-1][1] < gap_frames:
                merged[-1][1] = int(b)
            else:
                merged.append([int(a), int(b)])
        for a, b in merged:
            if b - a >= turn_frames:
                turns.append((round(a * FRAME_SECONDS, 2), round(b * FRAME_SECONDS, 2), voice))
    return sorted(turns)


def load_diarizer(alias: str = "sortformer-4spk-v2", config: StreamingConfig = DEFAULT_CONFIG,
                  providers: list[str] | None = None) -> SortformerDiarizer:
    """Download the step graph of a registered model and open it.

    Only "sortformer-4spk-v2" is registered. It labels at most 4 voices.
    """
    if alias not in DIARIZER_REGISTRY:
        raise KeyError(f"unknown diarizer {alias!r}; available: {sorted(DIARIZER_REGISTRY)}")
    if _HF_REVISION is None:
        raise RuntimeError(
            f"The Sortformer ONNX files are not on the Hub yet ({_HF_REPO} is empty). "
            "Export them with conversion/export_sortformer.py and open them with "
            "SortformerDiarizer.from_path().")
    path = hf_hub_download(repo_id=_HF_REPO, filename=DIARIZER_REGISTRY[alias].hf_file,
                           revision=_HF_REVISION)
    return SortformerDiarizer.from_path(path, config, providers)
