# Feature frontend
<!-- agent-hint
covers: how compute_fbank makes fbank80 features, the window and normalisation per model, the raw frontend
source: speakeronnx/embedder.py (compute_fbank, _mel_filterbank, SpeakerEmbedder.embed)
generated: no
verify: python -c "import inspect,sys;from speakeronnx.embedder import compute_fbank as f;p=inspect.signature(f).parameters;sys.exit([(k,v.default) for k,v in p.items() if k!='audio']!=[('sample_rate',16000),('num_mel_bins',80),('frame_length_ms',25.0),('frame_shift_ms',10.0),('dither',0.0),('window','hamming'),('normalisation','cmn'),('apply_cmn',None)])"
see: models.md
-->

This page tells how speakeronnx makes the model input from a waveform. Twelve models use the fbank80 frontend. `redimnet-b2` uses the raw frontend.

## Fbank80

`speakeronnx.embedder.compute_fbank` computes 80 log-Mel filterbank energies for each frame, in numpy. Each `ModelEntry` names its analysis window and its normalisation:

| Models | Window | Normalisation | Source of the setting |
|---|---|---|---|
| `wespeaker-*`, `campplus` | Hamming | `cmn` | WeSpeaker `wespeaker/dataset/processor.py`, `compute_fbank` |
| `campplus-zh-en-v2`, `eres2net-v2` | Povey | `cmn` | 3D-Speaker `speakerlab/process/processor.py`, `FBank` |
| `titanet-small-v2`, `titanet-large-v2` | Hann | `per_feature` | ONNX metadata `window_type` and `feature_normalize_type` |
| `campplus-zh-en`, `eres2net`, `titanet-small`, `titanet-large` | Hamming | `cmn` | None: these aliases keep the frontend of their stored embeddings |

An alias never changes its frontend, because stored embeddings must stay comparable. A corrected frontend has its own alias with a higher `frontend_revision`.

### Steps

```mermaid
flowchart TD
    A[Waveform at 16 kHz] --> B[Pre-emphasis 0.97 on the whole signal]
    B --> C[Frames of 25 ms, shift 10 ms]
    C --> D[Window: Hamming, Hann or Povey]
    D --> E[Power spectrum, FFT size the next power of 2 at or above the frame length]
    E --> F[80 mel bins, 20 Hz to half the sample rate]
    F --> G[Log energy]
    G --> H[Normalisation per clip]
    H --> I[Features, shape T x 80, float32]
```

- `cmn` subtracts the mean of each bin over time.
- `per_feature` also divides by the standard deviation of each bin plus 1e-5.
- The Povey window is a Hann window raised to the power 0.85.

The statistics come from the clip itself. The steps follow the Kaldi recipe in outline, but the frontend has no parity test against Kaldi. Kaldi removes the DC offset and pre-emphasises each frame. This frontend pre-emphasises the whole signal and keeps the DC offset.

The mel filterbank matrix is computed once for each `(num_mel_bins, n_fft, sample_rate)` key and kept in memory.

### Parameters of `compute_fbank`

| Parameter | Default | Value |
|---|---|---|
| `sample_rate` | 16000 | Rate of the waveform in Hz |
| `num_mel_bins` | 80 | Number of mel bins |
| `frame_length_ms` | 25.0 | Frame length in ms |
| `frame_shift_ms` | 10.0 | Frame shift in ms |
| `dither` | 0.0 | Gaussian noise added before pre-emphasis. `embed()` always uses 0.0 |
| `window` | `"hamming"` | `"hamming"`, `"hann"` or `"povey"` |
| `normalisation` | `"cmn"` | `"cmn"`, `"per_feature"` or `None` |
| `apply_cmn` | `None` | Deprecated, keyword only. `True` means `normalisation="cmn"`, `False` means `normalisation=None` |

The low edge of the filterbank (20 Hz) and the high edge (half the sample rate) are fixed in the code.

## Raw

`redimnet-b2` takes the waveform at 16 kHz, with the shape `[1, 1, samples]`. The ONNX graph computes its own mel spectrogram. speakeronnx applies no pre-emphasis and no normalisation to it. The registry description of the model gives the settings of that spectrogram: 72 mel bins and `f_max` 7600 Hz.

---
[← CLI reference](cli.md) · [Home](index.md) · [Speaker diarization →](diarization.md)
