# CLI reference
<!-- agent-hint
covers: the speakeronnx list, embed and verify commands, their flags, output and exit codes
source: speakeronnx/__main__.py
generated: no
verify: speakeronnx list | head -7 | diff - <(sed -n '/^```text$/,/^```$/p' docs/cli.md | sed '1d' | head -7)
see: api.md
-->

This page describes the `speakeronnx` command. Each subcommand loads one model. `--model` takes an alias from [models.md](models.md), and the default is `wespeaker-resnet34`.

## `speakeronnx list`

Prints each registered model with its repo, file, licence, dimension, rate and description.

```bash
speakeronnx list
```

The first entry of the output:

```text
wespeaker-resnet34
  HF repo  : Wespeaker/wespeaker-voxceleb-resnet34-LM
  File     : voxceleb_resnet34_LM.onnx
  License  : cc-by-4.0
  Embed dim: 256
  Samplerate: 16000 Hz
  WeSpeaker ResNet34 r-vector, large-margin finetuned on VoxCeleb2 Dev (5994 speakers). 6.63M params. Recommended default for English/multilingual speaker verification.
```

The description line is the `description` field of the model entry.

## `speakeronnx embed`

Computes the embedding of one WAV file, and prints its dimension and its norm.

```bash
speakeronnx embed clip.wav --model wespeaker-ecapa512
```

```text
dim=192  norm=1.000000
```

With `--verbose`, the command also prints the embedding as a Python list.

## `speakeronnx verify`

Compares two WAV files. The exit code is 0 for the same speaker and 1 for a different speaker.

```bash
speakeronnx verify aria.wav sonia.wav
```

```text
# the score depends on the clips
score=<cosine, 6 decimals>  threshold=0.45  verdict=DIFFERENT
```

`--threshold` sets the cosine threshold. Without it, the command uses the threshold of the model entry.

The exit code lets a shell script use the command:

```bash
for clip in clips/*.wav; do
    if speakeronnx verify enrolment.wav "$clip"; then
        echo "match: $clip"
    fi
done
```

---
[← API reference](api.md) · [Home](index.md) · [Feature frontend →](frontend.md)
