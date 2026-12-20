# API reference
<!-- agent-hint
covers: the public names of speakeronnx and speakeronnx.embedder.load_audio
source: speakeronnx/__init__.py, speakeronnx/embedder.py
generated: no
verify: python -c "import speakeronnx as s,sys;sys.exit(set(s.__all__)!={'SpeakerEmbedder','MODEL_REGISTRY','ModelEntry','DEFAULT_MODEL','cosine','verify','SortformerDiarizer','load_diarizer'} or len(s.MODEL_REGISTRY)!=13 or s.DEFAULT_MODEL!='wespeaker-resnet34')"
see: models.md, frontend.md, diarization.md
-->

This page describes each public name of `speakeronnx`, with its signature and its defaults.

```python
from speakeronnx import SpeakerEmbedder, cosine, verify, MODEL_REGISTRY, ModelEntry, DEFAULT_MODEL
from speakeronnx.embedder import load_audio
```

## `SpeakerEmbedder`

```python
SpeakerEmbedder(model: str = DEFAULT_MODEL, providers: Optional[List[str]] = None)
```

- `model` is an alias from `MODEL_REGISTRY`, or the path of an `.onnx` file. A path that is not a file raises `FileNotFoundError`.
- `providers` goes to `onnxruntime.InferenceSession`. The default is `["CPUExecutionProvider"]`.

The constructor downloads the model of an alias, then opens the ONNX session.

| Property | Type | Value |
|---|---|---|
| `entry` | `Optional[ModelEntry]` | The registry entry, or `None` for a path |
| `sample_rate` | `int` | The rate of the entry, or 16000 for a path |
| `embed_dim` | `Optional[int]` | The dimension of the entry, or `None` for a path |
| `threshold` | `float` | The threshold of the entry, or 0.45 for a path |

### `embed()`

```python
embed(source: Union[str, np.ndarray], sample_rate: Optional[int] = None) -> np.ndarray
```

`source` is the path of a WAV file, or a 1-D numpy array. For an array, give its rate in `sample_rate`, and `embed()` resamples it to `self.sample_rate`. An array without `sample_rate` raises a `DeprecationWarning`, and `embed()` takes it to be at `self.sample_rate`.

For a WAV file, `embed()` reads the rate from the file and ignores `sample_rate`.

`embed()` returns an L2-normalised 1-D float32 vector. When the peak of the audio is below one 16-bit step (1/32768), it returns the zero vector.

The steps are:

1. Load the audio and resample it to the rate of the model.
2. Compute the features with the frontend of the model (`fbank80` or `raw`). See [frontend.md](frontend.md).
3. Shape the input to the layout of the model, and add the extra feeds. See [models.md](models.md#input-layout-and-extra-feeds).
4. Run the ONNX session.
5. L2-normalise the output.

### `cosine()` and `verify()` methods

```python
cosine(a, b) -> float
verify(a, b, threshold: Optional[float] = None) -> Tuple[bool, float]
```

These methods call the module functions below. When `threshold` is `None`, `verify()` uses `self.threshold`.

## `cosine()`

```python
cosine(a: np.ndarray, b: np.ndarray) -> float
```

Returns the cosine similarity of two vectors, in `[-1, 1]`. When one vector has a norm of zero, it returns `0.0`.

## `verify()`

```python
verify(a: np.ndarray, b: np.ndarray, threshold: float = 0.45) -> Tuple[bool, float]
```

Returns `(same, score)`. `score` is the cosine similarity, and `same` is `True` when `score >= threshold`. A zero vector on one side gives `(False, 0.0)`, so two silent clips never verify. The value 0.45 is not calibrated for a model. See [advanced.md](advanced.md#calibrate-the-threshold).

## `load_audio()`

```python
load_audio(source: Union[str, np.ndarray], target_sr: int = 16000, sample_rate: Optional[int] = None) -> np.ndarray
```

Reads a WAV file, or takes an array, and returns a 1-D float32 array at `target_sr`. The WAV reader takes integer PCM of 8, 16, 24 or 32 bits and IEEE float of 32 or 64 bits, and averages the channels to mono.

An array has the dtype `float32`, `float64`, `int16`, `int32` or `uint8`. Another dtype raises `TypeError`. `load_audio` scales an integer array to [-1, 1). The shape is `(samples,)`, or `(samples, 1)` or `(samples, 2)`, which it averages to mono. A channels-first array, such as `(2, 16000)`, raises `ValueError`. An array without `sample_rate` raises a `DeprecationWarning` and is not resampled.

## `MODEL_REGISTRY` and `DEFAULT_MODEL`

`MODEL_REGISTRY` is a `dict` from alias to `ModelEntry`. It holds the 13 models in [models.md](models.md). `DEFAULT_MODEL` is `"wespeaker-resnet34"`.

## `ModelEntry`

A dataclass with these fields:

| Field | Default | Value |
|---|---|---|
| `alias` | | The key in `MODEL_REGISTRY` |
| `hf_repo` | | The Hugging Face repo id |
| `hf_file` | | The ONNX file in the repo |
| `license` | | The licence id |
| `embed_dim` | | The embedding dimension |
| `sample_rate` | | The input rate in Hz |
| `frontend` | | `"fbank80"` or `"raw"` |
| `num_mel_bins` | 80 | Mel bins of the fbank80 frontend |
| `frame_length_ms` | 25.0 | Frame length of the fbank80 frontend |
| `frame_shift_ms` | 10.0 | Frame shift of the fbank80 frontend |
| `input_layout` | `"BTF"` | `"BTF"` or `"BFT"` |
| `output_index` | 0 | The ONNX output that holds the embedding |
| `extra_feeds` | `None` | Extra inputs, for example `{"length": "T"}` for TitaNet |
| `description` | `""` | The text that `speakeronnx list` prints |
| `revision` | `None` | The Hugging Face commit of the download |
| `window` | `"hamming"` | `"hamming"`, `"hann"` or `"povey"` |
| `normalisation` | `"cmn"` | `"cmn"`, `"per_feature"` or `None` |
| `threshold` | 0.45 | The default threshold of `SpeakerEmbedder.verify()` |
| `frontend_revision` | 1 | The revision of `window` and `normalisation`. A corrected frontend gets its own alias |

`entry.download()` downloads the ONNX file with `huggingface_hub` at `revision`, and returns the local path. The file goes in the Hugging Face cache.

---
[← Models](models.md) · [Home](index.md) · [CLI reference →](cli.md)

## `load_diarizer()` and `SortformerDiarizer`

```python
load_diarizer(alias: str = "sortformer-4spk-v2", config: StreamingConfig = StreamingConfig(), providers=None) -> SortformerDiarizer
```

`SortformerDiarizer` gives the speaker activity of a recording, with at most 4 voices, and the speaker turns. See [diarization.md](diarization.md).
