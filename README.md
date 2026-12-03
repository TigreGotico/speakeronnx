# speakeronnx
<!-- agent-hint
covers: what speakeronnx does, install, the quickstart, links into docs/
source: speakeronnx/embedder.py, speakeronnx/__main__.py, pyproject.toml
generated: no
verify: python -c "import re,subprocess,sys;c,o=re.search(r'\`\`\`python\n(.*?)\`\`\`\n\nOutput:\n\n\`\`\`text\n(.*?)\`\`\`',open('README.md').read(),re.S).groups();sys.exit(subprocess.run([sys.executable,'-c',c],capture_output=True,text=True).stdout!=o)"
see: docs/index.md
-->

speakeronnx computes speaker embeddings with `onnxruntime`, and compares them to verify a speaker. It needs no torch at runtime. It downloads each ONNX model from Hugging Face on first use, at a pinned commit.

## Install

```bash
pip install speakeronnx
```

`soxr` is an optional resampler. Without it, speakeronnx resamples with a Kaiser-windowed sinc filter in numpy. To use `soxr`:

```bash
pip install speakeronnx soxr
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
    print(same)
```

Output:

```text
True
False
```

`verify` accepts a pair when the cosine similarity is 0.45 or more. The loop prints the verdict. `score` holds the similarity.

The same check from the shell:

```bash
speakeronnx verify a.wav b.wav    # exit code 0 for the same speaker, 1 for a different speaker
```

## Documentation

| Page | What you get there |
|---|---|
| [docs/index.md](docs/index.md) | The start page: install, quickstart, reading order |
| [docs/models.md](docs/models.md) | The 13 registered models, their licences, and the `-v2` aliases |
| [docs/api.md](docs/api.md) | The Python API |
| [docs/cli.md](docs/cli.md) | The `speakeronnx` command |
| [docs/frontend.md](docs/frontend.md) | The fbank80 and raw feature frontends |
| [docs/advanced.md](docs/advanced.md) | Custom models, GPU, threshold calibration, audio input |

The [`examples/`](examples/) folder holds scripts for embedding, verification, enrolment, custom models and GPU inference.

## Tests

```bash
pytest tests/ --ignore=tests/test_e2e.py    # no model download
pytest tests/test_e2e.py                    # downloads models
```

## Related projects

[TigreGotico/speechonnxmetrics](https://github.com/TigreGotico/speechonnxmetrics) uses speakeronnx for its speaker-similarity metric.
