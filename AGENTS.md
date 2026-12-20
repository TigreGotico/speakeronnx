# speakeronnx
<!-- agent-hint
covers: purpose, repository map, setup, tests, enforced rules
source: pyproject.toml, speakeronnx/, tests/
generated: no
verify: test -f speakeronnx/embedder.py && test -f tests/test_docs.py && test -f docs/index.md
see: README.md, docs/index.md
-->

speakeronnx computes speaker embeddings with onnxruntime and verifies speakers. It has no torch at runtime.

## Map

| Path | Contents |
|---|---|
| `speakeronnx/embedder.py` | `MODEL_REGISTRY`, `ModelEntry`, the WAV reader, the resampler, `compute_fbank`, `SpeakerEmbedder`, `cosine`, `verify` |
| `speakeronnx/__main__.py` | The `speakeronnx` command: `list`, `embed`, `verify` |
| `tests/` | Unit tests. `test_e2e.py` downloads models. `test_docs.py` compares the docs tables with `MODEL_REGISTRY` |
| `docs/` | User docs, start at `docs/index.md` |
| `examples/` | Scripts that use the public API |

## Setup and tests

```bash
uv venv && uv pip install --prerelease=allow -e ".[test]"
pytest tests/ --ignore=tests/test_e2e.py    # no download
pytest tests/test_e2e.py                    # downloads models
```

## Rules

- An alias never changes its frontend or its ONNX file. A stored embedding must stay comparable. A corrected frontend gets its own alias with a higher `frontend_revision` (`tests/test_model_frontend_config.py`).
- Each registry entry pins a Hugging Face commit in `revision`.
- The runtime dependencies are `numpy`, `onnxruntime` and `huggingface_hub`. `soxr` is optional.
- Each model row in the docs matches `MODEL_REGISTRY` (`tests/test_docs.py`).
