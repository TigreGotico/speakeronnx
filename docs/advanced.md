# Advanced usage
<!-- agent-hint
covers: custom ONNX files, execution providers, threshold calibration, audio input, resampling, the model cache
source: speakeronnx/embedder.py
generated: no
verify: python -c "import sys,wave,struct,tempfile,numpy as np;from speakeronnx.embedder import load_audio;f=tempfile.mktemp(suffix='.wav');w=open(f,'wb');d=np.zeros((8000,2),'<f8').tobytes();fmt=struct.pack('<HHIIHH',3,2,8000,8000*16,16,64);w.write(b'RIFF'+struct.pack('<I',4+8+16+8+len(d))+b'WAVEfmt '+struct.pack('<I',16)+fmt+b'data'+struct.pack('<I',len(d))+d);w.close();sys.exit(load_audio(f).shape!=(16000,))"
see: api.md, models.md
-->

This page covers the cases that the quickstart does not: a custom model, a GPU, your own threshold, and the audio that `embed()` accepts.

## Use a custom ONNX file

```python
from speakeronnx import SpeakerEmbedder

embedder = SpeakerEmbedder("/path/to/model.onnx")
embedding = embedder.embed("speaker.wav")
```

For a path, `embedder.entry` and `embedder.embed_dim` are `None`. The model gets the fbank80 frontend with the Hamming window and `cmn`, at 16 kHz, in the `BTF` layout. `embed()` reads the embedding from output 0. You cannot change these settings for a path. To use other settings for a file on Hugging Face, add a `ModelEntry` to `MODEL_REGISTRY`.

## Use a GPU

```python
embedder = SpeakerEmbedder(
    model="wespeaker-resnet34",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
```

speakeronnx gives the `providers` list to `onnxruntime.InferenceSession` as it is. onnxruntime selects the provider. Install the onnxruntime build that has the provider, for example `onnxruntime-gpu` for CUDA.

## Calibrate the threshold

Each model entry has a `threshold` of 0.45, and `SpeakerEmbedder.verify()` uses it when you give no threshold. No model has a calibrated value. To calibrate one, compute the scores of pairs of the same speaker and of pairs of different speakers, on your own data:

```python
from speakeronnx import SpeakerEmbedder, cosine

embedder = SpeakerEmbedder("wespeaker-resnet34")
same_scores = [cosine(embedder.embed(a), embedder.embed(b)) for a, b in same_speaker_pairs]
diff_scores = [cosine(embedder.embed(a), embedder.embed(b)) for a, b in diff_speaker_pairs]
```

Then choose the threshold that gives the false-accept and false-reject rates that you need.

## Audio input

- **WAV files:** integer PCM of 8, 16, 24 or 32 bits, or IEEE float of 32 or 64 bits. `WAVE_FORMAT_EXTENSIBLE` files are accepted.
- **Channels:** `embed()` averages the channels to mono.
- **Rate:** any rate. `embed()` resamples to the rate of the model.
- **Arrays:** give the rate in `sample_rate`. See [api.md](api.md#embed). The dtypes and shapes are in [api.md](api.md#load_audio).
- **Length:** a clip of fewer than 400 samples (25 ms at 16 kHz) raises `ValueError` in the fbank80 frontend.
- **Silence:** a clip with a peak below 1/32768 gives the zero vector.

speakeronnx does no voice activity detection. A clip with long silence or noise gives an embedding of that silence or noise too. Remove the silence before you call `embed()`.

## Resampling

When `soxr` is installed, speakeronnx resamples with `soxr` at quality `"HQ"`. Without `soxr`, it resamples with a Kaiser-windowed sinc filter in numpy.

## Model cache

`huggingface_hub` downloads the models into its cache. The `HF_HOME` variable sets the cache root. The default root is `~/.cache/huggingface`.

---
[← Speaker diarization](diarization.md) · [Home](index.md)
