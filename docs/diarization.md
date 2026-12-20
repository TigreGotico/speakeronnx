# Speaker diarization
<!-- agent-hint
covers: the Sortformer diarizer, its 4-voice limit, the streaming loop, segments, the export
source: speakeronnx/diarizer.py, conversion/export_sortformer.py, .github/workflows/export.yml
generated: no
verify: python -c "from speakeronnx.diarizer import DIARIZER_REGISTRY as r, SortformerDiarizer as d;assert list(r)==['sortformer-4spk-v2'] and d.activity and d.segments"
see: api.md, models.md
-->

Diarization answers "who spoke when". `speakeronnx` runs the streaming Sortformer of NVIDIA with `onnxruntime` and `numpy`. It has no torch at runtime.

## Voices

The model labels at most 4 voices. Voice numbers follow the order of first speech in the recording: voice 0 is the first speaker to talk. A recording with more than 4 speakers gets the extra speakers merged into the 4 voices.

## Quickstart

```python
from speakeronnx import load_diarizer

diarizer = load_diarizer("sortformer-4spk-v2")
activity, frame_seconds = diarizer.activity("meeting.wav")   # [frames, 4], 0.08 s per frame
for start, end, voice in diarizer.segments("meeting.wav"):
    print(f"{start:7.2f} {end:7.2f} voice {voice}")
```

`load_diarizer` downloads the ONNX file from the Hugging Face repo [`OpenVoiceOS-Model-Exports/sortformer-onnx`](https://huggingface.co/OpenVoiceOS-Model-Exports/sortformer-onnx) at the pinned commit `16237c6c0022129619d20c8486f611a20ba2d77b`. The file goes in the Hugging Face cache. To use a file that you exported yourself (see below), open it with `SortformerDiarizer.from_path("diar_streaming_sortformer_4spk-v2.onnx")`.

## API

| Name | Meaning |
|---|---|
| `load_diarizer(alias, config, providers)` | Download the ONNX file of an alias and return a `SortformerDiarizer` |
| `SortformerDiarizer.from_path(path, config, providers)` | Open an ONNX file on disk |
| `SortformerDiarizer.activity(source, sample_rate)` | Return `(activity, 0.08)`. `activity` is a float32 array `[frames, 4]` of probabilities, one row per 80 ms |
| `SortformerDiarizer.segments(source, sample_rate, threshold, min_gap, min_turn)` | Return a list of `(start, end, voice)` in seconds, sorted by start |
| `segments_from_activity(activity, threshold, min_gap, min_turn)` | The same post-processing on an activity matrix |

`source` is the path of a WAV file, or a 1-D array. For an array, give its rate in `sample_rate`. The diarizer resamples the audio to 16 kHz.

The post-processing of `segments` has three rules:

1. A frame is speech for a voice when its activity is above `threshold` (default 0.5).
2. A gap of less than `min_gap` seconds (default 0.25) inside one voice is closed.
3. A turn shorter than `min_turn` seconds (default 0.25) is dropped.

The rules count whole 80 ms frames. A gap of exactly `min_gap` stays open, and a turn of exactly `min_turn` stays. For example, `min_gap=0.56` closes gaps of 6 frames or fewer, and keeps a gap of 7 frames.

Turns of different voices can overlap in time.

## Streaming settings

The model reads the audio in chunks. A `StreamingConfig` sets the sizes in 80 ms frames.

| Field | Offline default | Meaning |
|---|---|---|
| `chunk_len` | 340 | Frames the step adds to the output |
| `right_context` | 40 | Future frames that the step reads |
| `fifo_len` | 40 | Recent frames that the step keeps in the FIFO |
| `update_period` | 300 | Frames that move from the FIFO to the speaker cache |
| `spkcache_len` | 188 | Frames of the speaker cache |

`StreamingConfig` raises `ValueError` for a value that is not an integer, or that is below the limit of NeMo: `chunk_len` and `update_period` at least 1, `right_context` and `fifo_len` at least 0, `spkcache_len` at least 16.

The default outputs 27.2 s of activity per step (340 frames). A step reads about 30.5 s of audio: the chunk, 40 frames of right context and one frame of left context. Smaller chunks give a lower latency and a higher cost. The model card of the NVIDIA model lists other settings.

## How it works

The ONNX file holds one streaming step: the pre-encoder, the FastConformer encoder and the Transformer head of `SortformerEncLabelModel.forward_for_export`. The step takes the features of a chunk, the speaker cache and the FIFO as explicit inputs, and returns the predictions for the three parts and the embeddings of the chunk.

Three parts run in numpy, in `speakeronnx/diarizer.py`:

- `log_mel` makes 128 log-mel features per 10 ms: pre-emphasis 0.97, a centred 512-point STFT with a 400-sample Hann window, the Slaney filterbank, and `log(x + 2**-24)`.
- `SortformerDiarizer.activity_from_features` runs the streaming loop. It cuts the features into chunks with one frame of left context, runs the step, and keeps the output of the chunk. It moves frames from the FIFO to the speaker cache. Until the first compression, the cache predictions are those of the current step. After it, they are those that the compression kept. NeMo does the same.
- `compress_spkcache` keeps the 188 most informative frames when the cache is full.

## Export

`conversion/export_sortformer.py` makes the ONNX file from the `.nemo` file. It needs torch and NeMo, which are not runtime dependencies. The workflow `.github/workflows/export.yml` runs it with CPU torch 2.9.1 and NeMo 3.1.0. It runs on a pull request that changes the diarizer, the script or the workflow, and on a manual start with the input `model`. It uploads the `.onnx` file as an Actions artifact, and nothing to the Hub. The file in the Hub repo comes from the artifact of run [50664431646](https://github.com/TigreGotico/speakeronnx/actions/runs/50664431646). That run exported revision `84edd514b8ef68004c10086918cd62f2148cbd59` of the NVIDIA model.

The script checks the parity against NeMo on 60 s of speech:

| Check | Limit |
|---|---|
| Mel features against the NeMo preprocessor | max abs diff 2e-3, same frame count |
| Activity against `SortformerEncLabelModel.diarize`, offline and low-latency settings | max abs diff 2e-2, same frame count, no cell on the other side of 0.5 |

The script exits with status 1 when a check is outside its limit.

## Models and licences

| Alias | Source model | Licence | Voices | Status |
|---|---|---|---|---|
| `sortformer-4spk-v2` | [nvidia/diar_streaming_sortformer_4spk-v2](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2) | CC-BY-4.0 | 4 | Registered |

The model [nvidia/Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (OpenMDW 1.1) is not registered. It is a different configuration of the same NeMo class: it labels 8 voices, it gives one frame per 10 ms, and it has a high-resolution output with an extra activity head. The loop of this library handles 4 voices and 80 ms frames.

---
[← Feature frontend](frontend.md) · [Home](index.md) · [Advanced usage →](advanced.md)
