# speakeronnx
<!-- agent-hint
covers: start page, install, quickstart, reading order of docs/
source: speakeronnx/embedder.py, pyproject.toml
generated: no
verify: python -c "import re,subprocess,sys;c,o=re.search(r'\`\`\`python\n(.*?)\`\`\`\n\nOutput:\n\n\`\`\`text\n(.*?)\`\`\`',open('docs/index.md').read(),re.S).groups();sys.exit(subprocess.run([sys.executable,'-c',c],capture_output=True,text=True).stdout!=o)"
see: README.md
-->

speakeronnx turns a voice clip into a speaker embedding with `onnxruntime`, and tells you if two clips have the same speaker.

The library registers 13 models. Each one downloads from Hugging Face on first use, at a pinned commit. The runtime dependencies are `numpy`, `onnxruntime` and `huggingface_hub`.

## Install

```bash
pip install speakeronnx          # soxr is an optional resampler
```

## Quickstart

The example cuts one 16 kHz clip of a speaker into two parts at 3.5 s. It compares the first part with the second part, and with a clip of a second speaker.

```python
from urllib.request import urlretrieve
from speakeronnx import SpeakerEmbedder, verify
from speakeronnx.embedder import load_audio

clips = "https://raw.githubusercontent.com/TigreGotico/voiceclonnx/0078dec/demo/"
aria, sonia = (load_audio(urlretrieve(f"{clips}reference_{name}.wav")[0]) for name in ("aria", "sonia"))
embedder = SpeakerEmbedder("wespeaker-resnet34")
first, second, other = (embedder.embed(x, sample_rate=16000) for x in (aria[:56000], aria[56000:], sonia))
for pair in ((first, second), (first, other)):
    same, score = verify(*pair)
    print(same, round(score, 2))
```

Output:

```text
True 0.77
False 0.19
```

`verify` accepts a pair when the cosine similarity is 0.45 or more.

## Pages

Read the pages in this order:

| Page | What you get there |
|---|---|
| [models.md](models.md) | The 13 registered models, their licences, and the `-v2` aliases |
| [api.md](api.md) | `SpeakerEmbedder`, `cosine`, `verify`, `ModelEntry` and `load_audio` |
| [cli.md](cli.md) | The `speakeronnx list`, `embed` and `verify` commands |
| [frontend.md](frontend.md) | How the fbank80 and raw frontends make the model input |
| [diarization.md](diarization.md) | The Sortformer speaker diarizer, its 4-voice limit, segments and the export |
| [advanced.md](advanced.md) | Custom ONNX files, GPU providers, threshold calibration, audio input |
