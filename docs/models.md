# Models
<!-- agent-hint
covers: the registered models, their Hugging Face source, licence, input layout, and the -v2 aliases
source: speakeronnx/embedder.py (MODEL_REGISTRY)
generated: no
verify: python -m pytest -q tests/test_docs.py
see: frontend.md, api.md
-->

This page lists the models in `speakeronnx.MODEL_REGISTRY` and tells you which alias to use to enrol a speaker.

The library registers 13 models. `speakeronnx list` prints the full entry of each model, with its description. Each model downloads from Hugging Face on first use, at the commit in `ModelEntry.revision`.

## Registered models

| Alias | Embed dim | Frontend | Layout | License | HF repo |
|---|---|---|---|---|---|
| `wespeaker-resnet34` | 256 | fbank80 | BTF | cc-by-4.0 | [Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) |
| `wespeaker-ecapa512` | 192 | fbank80 | BTF | cc-by-4.0 | [Wespeaker/wespeaker-ecapa-tdnn512-LM](https://huggingface.co/Wespeaker/wespeaker-ecapa-tdnn512-LM) |
| `wespeaker-resnet293` | 256 | fbank80 | BTF | cc-by-4.0 | [Wespeaker/wespeaker-voxceleb-resnet293-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM) |
| `campplus` | 512 | fbank80 | BTF | cc-by-4.0 | [csukuangfj/speaker-embedding-models](https://huggingface.co/csukuangfj/speaker-embedding-models) |
| `campplus-zh-en` | 192 | fbank80 | BTF | apache-2.0 | [csukuangfj/speaker-embedding-models](https://huggingface.co/csukuangfj/speaker-embedding-models) |
| `eres2net` | 192 | fbank80 | BTF | apache-2.0 | [csukuangfj/speaker-embedding-models](https://huggingface.co/csukuangfj/speaker-embedding-models) |
| `titanet-small` | 192 | fbank80 | BFT | cc-by-4.0 | [csukuangfj/speaker-embedding-models](https://huggingface.co/csukuangfj/speaker-embedding-models) |
| `titanet-large` | 192 | fbank80 | BFT | cc-by-4.0 | [csukuangfj/speaker-embedding-models](https://huggingface.co/csukuangfj/speaker-embedding-models) |
| `redimnet-b2` | 192 | raw | BTF | apache-2.0 | [OpenVoiceOS-Model-Exports/redimnet-b2-vox2-onnx](https://huggingface.co/OpenVoiceOS-Model-Exports/redimnet-b2-vox2-onnx) |
| `campplus-zh-en-v2` | 192 | fbank80 | BTF | apache-2.0 | [csukuangfj/speaker-embedding-models](https://huggingface.co/csukuangfj/speaker-embedding-models) |
| `eres2net-v2` | 192 | fbank80 | BTF | apache-2.0 | [csukuangfj/speaker-embedding-models](https://huggingface.co/csukuangfj/speaker-embedding-models) |
| `titanet-small-v2` | 192 | fbank80 | BFT | cc-by-4.0 | [csukuangfj/speaker-embedding-models](https://huggingface.co/csukuangfj/speaker-embedding-models) |
| `titanet-large-v2` | 192 | fbank80 | BFT | cc-by-4.0 | [csukuangfj/speaker-embedding-models](https://huggingface.co/csukuangfj/speaker-embedding-models) |

`wespeaker-resnet34` is the default model (`speakeronnx.DEFAULT_MODEL`). The `-v2` aliases have the same licence as the alias without `-v2`, because they use the same ONNX file.

## Choose an alias to enrol a speaker

An alias never changes the embeddings that it gives. A stored profile, such as an enrolled speaker, stays valid while you use the same alias.

The `-v2` aliases use the same ONNX file with the window and normalisation of the training recipe. Use them to enrol a speaker:

| To enrol a speaker, choose | Instead of | Frontend of the `-v2` alias |
|---|---|---|
| `campplus-zh-en-v2` | `campplus-zh-en` | Povey window, `cmn` |
| `eres2net-v2` | `eres2net` | Povey window, `cmn` |
| `titanet-small-v2` | `titanet-small` | Hann window, `per_feature` |
| `titanet-large-v2` | `titanet-large` | Hann window, `per_feature` |

The aliases without `-v2` keep the Hamming window and `cmn`, so the profiles that you enrolled with them still match their speakers. An embedding from an alias and an embedding from its `-v2` alias are not comparable. To move a profile to a `-v2` alias, enrol the speaker again. `ModelEntry.frontend_revision` is 1 for the old frontend and 2 for the `-v2` frontend. A profile store can record it next to each profile.

## Input layout and extra feeds

`SpeakerEmbedder.embed()` shapes the input for each model:

| Layout | Shape | Models |
|---|---|---|
| `BTF` | `[1, T, 80]` | WeSpeaker, CAM++, ERes2Net |
| `BFT` | `[1, 80, T]` | TitaNet |
| raw | `[1, 1, samples]` | `redimnet-b2` |

The TitaNet models also get a `length` input, an `int64` array that holds the frame count. They have two outputs, and the embedding is output 1. All other models give the embedding at output 0.

## Licences

| Source | Licence |
|---|---|
| [Wespeaker](https://huggingface.co/Wespeaker) models | cc-by-4.0 |
| [csukuangfj/speaker-embedding-models](https://huggingface.co/csukuangfj/speaker-embedding-models) | cc-by-4.0 for `campplus` and TitaNet, apache-2.0 for `campplus-zh-en` and `eres2net` |
| [OpenVoiceOS-Model-Exports/redimnet-b2-vox2-onnx](https://huggingface.co/OpenVoiceOS-Model-Exports/redimnet-b2-vox2-onnx) | apache-2.0 |

---
[Home](index.md) · [API reference →](api.md)
