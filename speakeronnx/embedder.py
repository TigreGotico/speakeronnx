"""Core speaker embedding engine — pure onnxruntime + numpy.

No torch, no librosa, no soundfile at runtime.
Audio loading: a RIFF reader in numpy (integer PCM and IEEE float WAV) + numpy resampling.
Feature frontend: 80-dim log-Mel filterbank (Fbank). Each model entry names the
analysis window and the feature normalisation that its training recipe uses. The
frontend follows the Kaldi recipe in outline. It has no parity test against Kaldi.
"""

from __future__ import annotations

import math
import struct
import os
import warnings
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

from speakeronnx.version import VERSION_MAJOR

# ---------------------------------------------------------------------------
# Public data model
# ---------------------------------------------------------------------------

@dataclass
class ModelEntry:
    """Registry entry describing one speaker-embedding ONNX model."""
    alias: str
    hf_repo: str
    hf_file: str
    license: str
    embed_dim: int
    sample_rate: int
    frontend: str          # "fbank80" (log-Mel filterbank) or "raw" (waveform)
    num_mel_bins: int = 80
    frame_length_ms: float = 25.0
    frame_shift_ms: float = 10.0
    input_layout: str = "BTF"       # "BTF" = [B, T, F]; "BFT" = [B, F, T]
    output_index: int = 0            # which output contains the embedding
    extra_feeds: Optional[Dict[str, str]] = None  # extra ONNX feed entries, "T" = frame count
    description: str = ""
    revision: Optional[str] = None  # Hugging Face commit; None takes the head of main
    window: str = "hamming"         # "hamming", "hann" or "povey"
    normalisation: Optional[str] = "cmn"  # "cmn", "per_feature" or None
    threshold: float = 0.45         # cosine score at or above which verify accepts
    # Revision of the window and normalisation. An alias keeps its frontend, so the
    # embeddings stored under it stay comparable; a corrected frontend gets a new alias.
    frontend_revision: int = 1

    def download(self) -> str:
        """Download the ONNX file via huggingface_hub into the shared HF cache."""
        return hf_hub_download(repo_id=self.hf_repo, filename=self.hf_file, revision=self.revision)


MODEL_REGISTRY: Dict[str, ModelEntry] = {
    "wespeaker-resnet34": ModelEntry(
        alias="wespeaker-resnet34",
        hf_repo="Wespeaker/wespeaker-voxceleb-resnet34-LM",
        revision="f0c48c298fd835726c27956a5d617bad7115627e",
        hf_file="voxceleb_resnet34_LM.onnx",
        license="cc-by-4.0",
        embed_dim=256,
        sample_rate=16000,
        frontend="fbank80",
        description=(
            "WeSpeaker ResNet34 r-vector, large-margin finetuned on "
            "VoxCeleb2 Dev (5994 speakers). 6.63M params. Recommended "
            "default for English/multilingual speaker verification."
        ),
    ),
    "wespeaker-ecapa512": ModelEntry(
        alias="wespeaker-ecapa512",
        hf_repo="Wespeaker/wespeaker-ecapa-tdnn512-LM",
        revision="a2f3dcb1c8702caccc7a55ceb57f5e8d1842112b",
        hf_file="voxceleb_ECAPA512_LM.onnx",
        license="cc-by-4.0",
        embed_dim=192,
        sample_rate=16000,
        frontend="fbank80",
        description=(
            "WeSpeaker ECAPA-TDNN-512 x-vector, large-margin finetuned on "
            "VoxCeleb2 Dev (5994 speakers). 6.19M params. Good alternative "
            "to the ResNet34 model."
        ),
    ),
    # ------------------------------------------------------------------
    # Issue #4 — WeSpeaker ResNet293
    # ------------------------------------------------------------------
    "wespeaker-resnet293": ModelEntry(
        alias="wespeaker-resnet293",
        hf_repo="Wespeaker/wespeaker-voxceleb-resnet293-LM",
        revision="6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83",
        hf_file="voxceleb_resnet293_LM.onnx",
        license="cc-by-4.0",
        embed_dim=256,
        sample_rate=16000,
        frontend="fbank80",
        description=(
            "WeSpeaker ResNet293 r-vector, large-margin finetuned on "
            "VoxCeleb2 Dev (5994 speakers). 28.62M params. The largest "
            "WeSpeaker model — best accuracy at higher compute cost."
        ),
    ),
    # ------------------------------------------------------------------
    # Issue #2 — CAM++ (WeSpeaker variant, English)
    # ------------------------------------------------------------------
    "campplus": ModelEntry(
        alias="campplus",
        hf_repo="csukuangfj/speaker-embedding-models",
        revision="0743f301363dec56491a490f6d6cbc9d67f9a3bf",
        hf_file="wespeaker_en_voxceleb_CAM++_LM.onnx",
        license="cc-by-4.0",
        embed_dim=512,
        sample_rate=16000,
        frontend="fbank80",
        description=(
            "WeSpeaker CAM++ (large-margin finetuned) on VoxCeleb2 Dev. "
            "D-TDNN backbone with multi-granularity pooling. 512-dim "
            "embedding. English, VoxCeleb trained."
        ),
    ),
    # ------------------------------------------------------------------
    # Issue #2 — CAM++ (3D-Speaker multilingual)
    # ------------------------------------------------------------------
    "campplus-zh-en": ModelEntry(
        alias="campplus-zh-en",
        hf_repo="csukuangfj/speaker-embedding-models",
        revision="0743f301363dec56491a490f6d6cbc9d67f9a3bf",
        hf_file="3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        license="apache-2.0",
        embed_dim=192,
        sample_rate=16000,
        frontend="fbank80",
        description=(
            "3D-Speaker CAM++ advanced multilingual model (zh+en). "
            "D-TDNN backbone, 192-dim embedding, Apache-2.0. "
            "Good for Mandarin/English mixed verification."
        ),
    ),
    # ------------------------------------------------------------------
    # Issue #5 — ERes2Net (English, VoxCeleb)
    # ------------------------------------------------------------------
    "eres2net": ModelEntry(
        alias="eres2net",
        hf_repo="csukuangfj/speaker-embedding-models",
        revision="0743f301363dec56491a490f6d6cbc9d67f9a3bf",
        hf_file="3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
        license="apache-2.0",
        embed_dim=192,
        sample_rate=16000,
        frontend="fbank80",
        description=(
            "3D-Speaker ERes2Net trained on VoxCeleb. 192-dim embedding. "
            "Apache-2.0. Lightweight English speaker verification."
        ),
    ),
    # ------------------------------------------------------------------
    # Issue #3 — TitaNet small (NeMo)
    # ------------------------------------------------------------------
    "titanet-small": ModelEntry(
        alias="titanet-small",
        hf_repo="csukuangfj/speaker-embedding-models",
        revision="0743f301363dec56491a490f6d6cbc9d67f9a3bf",
        hf_file="nemo_en_titanet_small.onnx",
        license="cc-by-4.0",
        embed_dim=192,
        sample_rate=16000,
        frontend="fbank80",
        input_layout="BFT",
        output_index=1,
        extra_feeds={"length": "T"},
        description=(
            "NVIDIA NeMo TitaNet-small speaker embedding model. "
            "192-dim embedding. Requires transposed input [B,80,T] "
            "and frame-count length tensor. ~40 MB."
        ),
    ),
    # ------------------------------------------------------------------
    # Issue #3 — TitaNet large (NeMo)
    # ------------------------------------------------------------------
    "titanet-large": ModelEntry(
        alias="titanet-large",
        hf_repo="csukuangfj/speaker-embedding-models",
        revision="0743f301363dec56491a490f6d6cbc9d67f9a3bf",
        hf_file="nemo_en_titanet_large.onnx",
        license="cc-by-4.0",
        embed_dim=192,
        sample_rate=16000,
        frontend="fbank80",
        input_layout="BFT",
        output_index=1,
        extra_feeds={"length": "T"},
        description=(
            "NVIDIA NeMo TitaNet-large speaker embedding model. "
            "192-dim embedding. Larger capacity than titanet-small. "
            "~101 MB."
        ),
    ),
    # ------------------------------------------------------------------
    # Issue #6 — ReDimNet b2 (compact high-accuracy)
    # ------------------------------------------------------------------
    "redimnet-b2": ModelEntry(
        alias="redimnet-b2",
        hf_repo="OpenVoiceOS/redimnet-b2-vox2-onnx",
        revision="5127cc45350579cafea037f82634c2be04ca712d",
        hf_file="redimnet_b2_vox2.onnx",
        license="apache-2.0",
        embed_dim=192,
        sample_rate=16000,
        frontend="raw",
        description=(
            "ReDimNet b2 (Reshape Dimensions Network) from Interspeech 2024. "
            "Compact high-accuracy model (1.8M params). Accepts raw 16kHz "
            "audio waveform with internal MelSpectrogram frontend (72 mel "
            "bins, f_max=7600). 192-dim embedding. Apache-2.0."
        ),
    ),
}

# Training recipes behind the window and normalisation of each entry:
# WeSpeaker wespeaker/dataset/processor.py compute_fbank uses window_type='hamming'
# and apply_cmvn subtracts the mean. 3D-Speaker speakerlab/process/processor.py FBank
# calls Kaldi.fbank with the default Povey window and subtracts the mean. The NeMo
# TitaNet files carry window_type='hann' and feature_normalize_type='per_feature'
# in their ONNX metadata.
# The "-v2" entries use the frontend of the recipe. The entries they copy keep the
# Hamming window and mean subtraction, so the embeddings stored under them still match.
MODEL_REGISTRY.update({
    f"{alias}-v2": replace(
        MODEL_REGISTRY[alias],
        alias=f"{alias}-v2",
        window=window,
        normalisation=normalisation,
        frontend_revision=2,
    )
    for alias, window, normalisation in (
        ("campplus-zh-en", "povey", "cmn"),
        ("eres2net", "povey", "cmn"),
        ("titanet-small", "hann", "per_feature"),
        ("titanet-large", "hann", "per_feature"),
    )
})

DEFAULT_MODEL = "wespeaker-resnet34"

# ---------------------------------------------------------------------------
# Audio loading — a RIFF reader in numpy, no librosa/soundfile
# ---------------------------------------------------------------------------

WAVE_FORMAT_PCM = 0x0001
WAVE_FORMAT_IEEE_FLOAT = 0x0003
WAVE_FORMAT_EXTENSIBLE = 0xFFFE


def _load_wav(path: str) -> Tuple[np.ndarray, int]:
    """Load a WAV file into a float32 numpy array normalised to [-1, 1].

    Supports integer PCM (8/16/24/32-bit) and IEEE float (32/64-bit), also
    when the fmt chunk uses WAVE_FORMAT_EXTENSIBLE. The format tag decides how
    the samples are read. Returns (samples, sample_rate). Stereo is down-mixed
    to mono.
    """
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Not a RIFF/WAVE file: {path}")

    fmt = data = None
    pos = 12
    while pos + 8 <= len(raw):
        chunk_id = raw[pos:pos + 4]
        size = struct.unpack_from("<I", raw, pos + 4)[0]
        body = raw[pos + 8:pos + 8 + size]
        if chunk_id == b"fmt ":
            fmt = body
        elif chunk_id == b"data":
            data = body
        pos += 8 + size + (size & 1)  # chunks are padded to an even size
    if fmt is None or data is None:
        raise ValueError(f"WAV file without a fmt or data chunk: {path}")

    format_tag, n_channels, framerate, _, block_align, bits = struct.unpack_from("<HHIIHH", fmt)
    if format_tag == WAVE_FORMAT_EXTENSIBLE and len(fmt) >= 26:
        format_tag = struct.unpack_from("<H", fmt, 24)[0]  # first two bytes of the SubFormat GUID
    sample_width = block_align // n_channels
    data = data[:len(data) - len(data) % block_align]

    if format_tag == WAVE_FORMAT_PCM and sample_width == 1:
        audio = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif format_tag == WAVE_FORMAT_PCM and sample_width == 2:
        audio = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif format_tag == WAVE_FORMAT_PCM and sample_width == 3:
        b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        audio = np.where(v & 0x800000, v - 0x1000000, v).astype(np.float32) / 8388608.0
    elif format_tag == WAVE_FORMAT_PCM and sample_width == 4:
        audio = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
    elif format_tag == WAVE_FORMAT_IEEE_FLOAT and sample_width == 4:
        audio = np.frombuffer(data, dtype="<f4").astype(np.float32)
    elif format_tag == WAVE_FORMAT_IEEE_FLOAT and sample_width == 8:
        audio = np.frombuffer(data, dtype="<f8").astype(np.float32)
    else:
        raise ValueError(f"Unsupported WAV format: tag {format_tag:#06x}, {bits} bits per sample")

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    return audio.astype(np.float32), framerate


def _sinc_kernel(
    orig_freq: int, new_freq: int, gcd: int,
    lowpass_filter_width: int, rolloff: float, beta: float,
):
    orig_freq = int(orig_freq) // gcd
    new_freq = int(new_freq) // gcd
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)

    idx = np.arange(-width, width + orig_freq, dtype=np.float64)[None, None] / orig_freq
    t = np.arange(0, -new_freq, -1, dtype=np.float64)[:, None, None] / new_freq + idx
    t = t * base_freq
    t = np.clip(t, -lowpass_filter_width, lowpass_filter_width)

    window = np.i0(beta * np.sqrt(1 - (t / lowpass_filter_width) ** 2)) / np.i0(beta)

    t = t * math.pi
    scale = base_freq / orig_freq
    kernels = np.where(t == 0, 1.0, np.sin(t) / np.where(t == 0, 1.0, t))
    kernels = kernels * window * scale
    return kernels.astype(np.float32), width, orig_freq, new_freq


def _kaiser_resample(
    x: np.ndarray, orig_sr: int, new_sr: int, *,
    lowpass_filter_width: int = 16, rolloff: float = 0.945,
    beta: float = 14.769656459379492,
) -> np.ndarray:
    """Resample mono float32 ``x`` with a Kaiser-windowed sinc filter."""
    if orig_sr == new_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    g = math.gcd(int(orig_sr), int(new_sr))
    kernel, width, orig_freq, new_freq = _sinc_kernel(
        orig_sr, new_sr, g, lowpass_filter_width, rolloff, beta
    )
    length = x.shape[0]
    padded = np.pad(x.astype(np.float32), (width, width + orig_freq))
    K = kernel.shape[-1]
    # strided windows: [num_frames, K] with step = orig_freq
    n_frames = (padded.shape[0] - K) // orig_freq + 1
    windows = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, K),
        strides=(padded.strides[0] * orig_freq, padded.strides[0]),
    )
    # [num_frames, new_freq] = windows @ kernel[c].T, then interleave phases row-major
    out = windows @ kernel[:, 0, :].T  # (n_frames, new_freq)
    resampled = out.reshape(-1)
    target_len = int(math.ceil(new_freq * length / orig_freq))
    return np.ascontiguousarray(resampled[:target_len], dtype=np.float32)


def _resample_numpy(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample with ``soxr`` when installed, else a Kaiser-windowed sinc filter in numpy."""
    if orig_sr == target_sr:
        return audio
    try:
        import soxr
        return soxr.resample(audio, orig_sr, target_sr, quality="HQ").astype(np.float32)
    except ImportError:
        pass
    out = _kaiser_resample(audio.astype(np.float32), orig_sr, target_sr)
    n_out = int(round(len(audio) * target_sr / orig_sr))
    out = out[:n_out]
    return np.pad(out, (0, n_out - len(out)))


def _array_to_mono(source: np.ndarray) -> np.ndarray:
    """Scale an integer array to [-1, 1) and downmix (samples, 1 or 2) to 1-D float32."""
    if source.dtype in (np.float32, np.float64):
        audio = source.astype(np.float32)
    elif source.dtype == np.int16:
        audio = source / 32768.0
    elif source.dtype == np.int32:
        audio = source / 2147483648.0
    elif source.dtype == np.uint8:
        audio = (source - 128.0) / 128.0
    else:
        raise TypeError(f"unsupported audio dtype: {source.dtype}")
    audio = audio.astype(np.float32)
    if audio.ndim == 1:
        return audio
    if audio.ndim == 2 and audio.shape[1] in (1, 2):
        return audio.mean(axis=1).astype(np.float32)
    if audio.ndim == 2 and audio.shape[0] <= 8 and audio.shape[1] > 8:
        raise ValueError(
            f"got shape {audio.shape}: channels-first, expected (samples, channels)"
        )
    raise ValueError(f"expected (samples,) or (samples, 1 or 2), got {audio.shape}")


def load_audio(
    source: Union[str, np.ndarray],
    target_sr: int = 16000,
    sample_rate: Optional[int] = None,
) -> np.ndarray:
    """Load audio from a file path or accept a pre-loaded float32 numpy array.

    Parameters
    ----------
    source:
        Path to a WAV file, or a 1-D numpy array at *sample_rate*.
    target_sr:
        Desired sample rate in Hz (model's expected rate).
    sample_rate:
        Sample rate of an array *source*. A WAV file carries its own rate.
        An array without it raises DeprecationWarning and is taken to be at
        *target_sr*; a later release raises ValueError.

    Returns
    -------
    np.ndarray
        1-D float32 array, sample rate == target_sr.
    """
    if isinstance(source, np.ndarray):
        audio = _array_to_mono(source)
        if sample_rate is None:
            warnings.warn(
                "an array input without sample_rate= is taken to be at "
                f"{target_sr} Hz; pass sample_rate= explicitly",
                DeprecationWarning,
                stacklevel=3,
            )
            return audio
        return _resample_numpy(audio, sample_rate, target_sr)
    audio, sr = _load_wav(source)
    if sr != target_sr:
        audio = _resample_numpy(audio, sr, target_sr)
    return audio


# ---------------------------------------------------------------------------
# Fbank feature frontend — matches WeSpeaker training pipeline
# ---------------------------------------------------------------------------

def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(
    num_mel_bins: int,
    n_fft: int,
    sample_rate: int,
    low_freq: float = 20.0,
    high_freq: Optional[float] = None,
) -> np.ndarray:
    """Build a [num_mel_bins, n_fft//2+1] mel filterbank matrix."""
    if high_freq is None:
        high_freq = sample_rate / 2.0
    mel_low = _hz_to_mel(low_freq)
    mel_high = _hz_to_mel(high_freq)
    mel_points = np.linspace(mel_low, mel_high, num_mel_bins + 2)
    hz_points = np.array([_mel_to_hz(m) for m in mel_points])
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    fbank = np.zeros((num_mel_bins, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, num_mel_bins + 1):
        f_m_minus = bin_points[m - 1]
        f_m = bin_points[m]
        f_m_plus = bin_points[m + 1]
        for k in range(f_m_minus, f_m):
            if f_m - f_m_minus > 0:
                fbank[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            if f_m_plus - f_m > 0:
                fbank[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)
    return fbank


# Cache filterbanks to avoid recomputation
_FBANK_CACHE: Dict[Tuple, np.ndarray] = {}

_WINDOWS = {
    "hamming": np.hamming,
    "hann": np.hanning,
    "povey": lambda n: np.hanning(n) ** 0.85,
}

_APPLY_CMN_REMOVAL = f"{VERSION_MAJOR + 1}.0.0"

#: One step of 16-bit PCM. A clip whose peak stays below it is digital silence.
SILENCE_PEAK = 1.0 / 32768.0


def compute_fbank(
    audio: np.ndarray,
    sample_rate: int = 16000,
    num_mel_bins: int = 80,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    dither: float = 0.0,
    window: str = "hamming",
    normalisation: Optional[str] = "cmn",
    *,
    apply_cmn: Optional[bool] = None,
) -> np.ndarray:
    """Compute log-Mel filterbank features with optional normalisation.

    Parameters
    ----------
    audio:
        1-D float32 waveform at *sample_rate*.
    sample_rate:
        Sample rate in Hz.
    num_mel_bins:
        Number of mel filterbank channels (80 for WeSpeaker models).
    frame_length_ms:
        Frame length in milliseconds.
    frame_shift_ms:
        Frame shift / hop size in milliseconds.
    dither:
        Amount of dithering noise (0.0 = disabled, matches WeSpeaker eval).
    window:
        Analysis window: ``"hamming"``, ``"hann"``, or ``"povey"`` (the Kaldi
        default, a Hann window raised to the power 0.85).
    normalisation:
        ``"cmn"`` subtracts the mean of each bin over time. ``"per_feature"`` also
        divides by the standard deviation of each bin plus 1e-5, as NeMo does.
        ``None`` leaves the log energies as they are.
    apply_cmn:
        Deprecated. ``True`` means ``normalisation="cmn"`` and ``False`` means
        ``normalisation=None``.

    Returns
    -------
    np.ndarray
        Shape ``(T, num_mel_bins)`` float32 feature matrix.
    """
    if apply_cmn is not None:
        warnings.warn(
            "compute_fbank(apply_cmn=...) is deprecated and will be removed in "
            f"speakeronnx {_APPLY_CMN_REMOVAL}; use normalisation='cmn' or normalisation=None",
            DeprecationWarning,
            stacklevel=2,
        )
        normalisation = "cmn" if apply_cmn else None

    if audio.ndim != 1:
        raise ValueError(f"compute_fbank needs a 1-D waveform, got shape {audio.shape}")

    frame_length = int(sample_rate * frame_length_ms / 1000)
    frame_shift = int(sample_rate * frame_shift_ms / 1000)
    n_fft = 1
    while n_fft < frame_length:
        n_fft *= 2

    # Build / retrieve filterbank
    fb_key = (num_mel_bins, n_fft, sample_rate)
    if fb_key not in _FBANK_CACHE:
        _FBANK_CACHE[fb_key] = _mel_filterbank(num_mel_bins, n_fft, sample_rate)
    fbank_mat = _FBANK_CACHE[fb_key]

    if dither > 0.0:
        audio = audio + dither * np.random.randn(len(audio)).astype(np.float32)

    # Pre-emphasis
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1]).astype(np.float32)

    # Frame the signal
    n_frames = 1 + (len(audio) - frame_length) // frame_shift
    if n_frames <= 0:
        raise ValueError(
            f"Audio too short ({len(audio)} samples) for frame_length={frame_length}"
        )

    # Build frame matrix using stride tricks
    frames = np.lib.stride_tricks.as_strided(
        audio,
        shape=(n_frames, frame_length),
        strides=(audio.strides[0] * frame_shift, audio.strides[0]),
    ).copy()

    frames *= _WINDOWS[window](frame_length).astype(np.float32)

    # Power spectrum
    mag = np.abs(np.fft.rfft(frames, n=n_fft)).astype(np.float32)
    power = mag ** 2  # (T, n_fft//2+1)

    # Apply mel filterbank
    mel_power = power @ fbank_mat.T  # (T, num_mel_bins)

    # Log with floor for numerical stability
    mel_power = np.maximum(mel_power, 1e-10)
    log_mel = np.log(mel_power).astype(np.float32)

    if normalisation == "cmn":
        log_mel -= log_mel.mean(axis=0, keepdims=True)
    elif normalisation == "per_feature":
        x = log_mel.astype(np.float64)
        log_mel = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, ddof=1, keepdims=True) + 1e-5)
    elif normalisation is not None:
        raise ValueError(f"Unknown normalisation: {normalisation!r}")

    return log_mel.astype(np.float32)


# ---------------------------------------------------------------------------
# Cosine similarity helpers
# ---------------------------------------------------------------------------

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two embedding vectors, in [-1, 1]."""
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def verify(
    a: np.ndarray,
    b: np.ndarray,
    threshold: float = 0.45,
) -> Tuple[bool, float]:
    """Verify whether two embeddings belong to the same speaker.

    Parameters
    ----------
    a, b:
        Speaker embedding vectors (from :meth:`SpeakerEmbedder.embed`).
    threshold:
        Cosine similarity threshold. Scores above this are accepted as the
        same speaker. Default 0.45 is a reasonable starting point; tune on
        your own data for the desired FAR/FRR trade-off.

    Returns
    -------
    (is_same_speaker, score):
        ``is_same_speaker`` is True when ``score >= threshold``. A zero vector
        on either side gives ``(False, 0.0)`` for every threshold.
    """
    if not (np.any(a) and np.any(b)):
        return False, 0.0  # the zero vector is the embedding of silence
    score = cosine(a, b)
    return score >= threshold, score


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class SpeakerEmbedder:
    """Extract speaker embeddings using an ONNX model.

    Parameters
    ----------
    model:
        Alias from ``MODEL_REGISTRY`` (e.g. ``"wespeaker-resnet34"``) or
        an absolute path to a ``.onnx`` file.
    providers:
        ONNX Runtime execution providers list.  Defaults to CPU.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        providers: Optional[List[str]] = None,
    ):
        if providers is None:
            providers = ["CPUExecutionProvider"]

        self._entry: Optional[ModelEntry]
        if model in MODEL_REGISTRY:
            self._entry = MODEL_REGISTRY[model]
            onnx_path = self._entry.download()
        else:
            # Treat as a filesystem path
            if not os.path.isfile(model):
                raise FileNotFoundError(f"ONNX model not found: {model!r}")
            self._entry = None
            onnx_path = model

        self._session = ort.InferenceSession(onnx_path, providers=providers)
        self._input_name = self._session.get_inputs()[0].name
        output_idx = self._entry.output_index if self._entry else 0
        self._output_name = self._session.get_outputs()[output_idx].name

    @property
    def entry(self) -> Optional[ModelEntry]:
        """The registry entry for this model, or None if loaded from a path."""
        return self._entry

    @property
    def sample_rate(self) -> int:
        """Expected audio sample rate in Hz."""
        if self._entry:
            return self._entry.sample_rate
        return 16000

    @property
    def embed_dim(self) -> Optional[int]:
        """Embedding dimension, or None if loaded from a custom path."""
        if self._entry:
            return self._entry.embed_dim
        return None

    def embed(
        self, source: Union[str, np.ndarray], sample_rate: Optional[int] = None
    ) -> np.ndarray:
        """Extract a speaker embedding vector.

        Parameters
        ----------
        source:
            Path to a WAV file, or a 1-D numpy array.
        sample_rate:
            Sample rate of an array *source*; the array is resampled to
            :attr:`sample_rate`. Ignored for a WAV file.

        Returns
        -------
        np.ndarray
            L2-normalised 1-D float32 embedding vector. Digital silence, a clip
            whose peak is below one 16-bit step, gives the zero vector, which
            :func:`verify` matches to no speaker.
        """
        audio = load_audio(source, target_sr=self.sample_rate, sample_rate=sample_rate)

        entry = self._entry
        if entry is None or entry.frontend == "fbank80":
            num_mel_bins = entry.num_mel_bins if entry else 80
            frame_length_ms = entry.frame_length_ms if entry else 25.0
            frame_shift_ms = entry.frame_shift_ms if entry else 10.0
            feats = compute_fbank(
                audio,
                sample_rate=self.sample_rate,
                num_mel_bins=num_mel_bins,
                frame_length_ms=frame_length_ms,
                frame_shift_ms=frame_shift_ms,
                dither=0.0,
                window=entry.window if entry else "hamming",
                normalisation=entry.normalisation if entry else "cmn",
            )
        elif entry.frontend == "raw":
            feats = audio  # pass raw waveform directly
        else:
            raise ValueError(f"Unknown frontend: {entry.frontend!r}")

        # Handle input shaping / transposition
        if entry and entry.frontend == "raw":
            feats_in = feats[np.newaxis, np.newaxis, :].astype(np.float32)
        elif entry and entry.input_layout == "BFT":
            feats_in = feats.T[np.newaxis, :, :].astype(np.float32)
        else:
            feats_in = feats[np.newaxis, :, :].astype(np.float32)

        # Build feed dict
        feed_dict = {self._input_name: feats_in}
        if entry and entry.extra_feeds:
            for name, value in entry.extra_feeds.items():
                if value == "T":
                    feed_dict[name] = np.array([feats.shape[0]], dtype=np.int64)
                else:
                    raise ValueError(f"Unknown extra_feed value: {value!r}")

        out = self._session.run([self._output_name], feed_dict)
        emb = out[0].ravel().astype(np.float32)
        if np.max(np.abs(audio), initial=0.0) < SILENCE_PEAK:
            return np.zeros_like(emb)

        # L2 normalise
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb /= norm
        return emb

    def cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two embeddings (instance method shortcut)."""
        return cosine(a, b)

    @property
    def threshold(self) -> float:
        """Default cosine threshold of :meth:`verify` for this model."""
        return self._entry.threshold if self._entry else 0.45

    def verify(
        self,
        a: np.ndarray,
        b: np.ndarray,
        threshold: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """Verify whether two embeddings are from the same speaker.

        ``threshold`` defaults to :attr:`threshold`, the value of the model entry.
        """
        return verify(a, b, threshold=self.threshold if threshold is None else threshold)
