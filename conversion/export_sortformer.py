"""Export the streaming Sortformer of NeMo to one ONNX step graph, and check the parity.

Needs torch, nemo_toolkit[asr], onnx, soundfile and huggingface_hub (not runtime
dependencies of speakeronnx). Run it in a throwaway environment:

    python conversion/export_sortformer.py --model sortformer-4spk-v2 --out out/

The graph is ``SortformerEncLabelModel.forward_for_export``: one streaming step with
the speaker cache and the FIFO as explicit inputs. The mel front-end and the cache
update are not in the graph. speakeronnx.diarizer runs them in numpy.

The parity check compares the activity of ``model.diarize`` with the activity of
the numpy loop over the ONNX graph, for 60 s of audio and two streaming settings,
and the numpy mel features with the NeMo preprocessor. The script exits with
status 1 when a number is above its limit (MEL_MAX_DIFF, ACTIVITY_MAX_DIFF), when
the frame counts differ, or when a cell is on one side of 0.5 in one result and
on the other side in the other.
"""
import argparse
import urllib.request
from pathlib import Path

import numpy as np

from speakeronnx.diarizer import SortformerDiarizer, StreamingConfig, log_mel

MODELS = {
    "sortformer-4spk-v2": ("nvidia/diar_streaming_sortformer_4spk-v2",
                           "diar_streaming_sortformer_4spk-v2.nemo"),
}
SETTINGS = {
    "offline": StreamingConfig(chunk_len=340, right_context=40, fifo_len=40,
                               update_period=300, spkcache_len=188),
    "low-latency": StreamingConfig(chunk_len=6, right_context=7, fifo_len=188,
                                   update_period=144, spkcache_len=188),
}
SAMPLES = "https://cdn-media.huggingface.co/speech_samples/sample{}.flac"
# Limits of the parity check. The float32 mel and the onnxruntime kernels give
# differences of about 4e-4 in the features and 6e-3 in the activity.
MEL_MAX_DIFF = 2e-3
ACTIVITY_MAX_DIFF = 2e-2


def load_audio_60s(paths):
    """About 60 s of 16 kHz speech: the files, or two Hub samples, repeated."""
    import soundfile
    if not paths:
        paths = []
        for n in (1, 2):
            local = Path(f"/tmp/sortformer_sample{n}.flac")
            if not local.exists():
                urllib.request.urlretrieve(SAMPLES.format(n), local)
            paths.append(str(local))
    clips = []
    for path in paths:
        clip, rate = soundfile.read(path, dtype="float32")
        assert rate == 16000, f"{path}: {rate} Hz, expected 16000"
        clips.append(clip if clip.ndim == 1 else clip.mean(axis=1))
    audio = np.concatenate(clips)
    while len(audio) < 60 * 16000:
        audio = np.concatenate([audio, *clips])
    return audio[:60 * 16000].astype(np.float32)


def set_streaming(model, cfg):
    modules = model.sortformer_modules
    modules.chunk_len = cfg.chunk_len
    modules.chunk_right_context = cfg.right_context
    modules.fifo_len = cfg.fifo_len
    modules.spkcache_update_period = cfg.update_period
    modules.spkcache_len = cfg.spkcache_len
    modules._check_streaming_parameters()


def export_step(model, path):
    """Export forward_for_export with dynamic time axes for the chunk, cache and FIFO."""
    model.export(
        str(path),
        input_example=model.streaming_input_examples(),
        dynamic_axes={
            "chunk": {1: "chunk_frames"},
            "spkcache": {1: "cache_frames"},
            "fifo": {1: "fifo_frames"},
            "spkcache_fifo_chunk_preds": {1: "total_frames"},
            "chunk_pre_encode_embs": {1: "chunk_embs"},
        },
    )


def add_metadata(path, model):
    import onnx
    proto = onnx.load(str(path))
    modules = model.sortformer_modules
    for key, value in {
        "n_speakers": modules.n_spk,
        "subsampling_factor": modules.subsampling_factor,
        "fc_d_model": modules.fc_d_model,
        "chunk_left_context": modules.chunk_left_context,
        "spkcache_sil_frames_per_spk": modules.spkcache_sil_frames_per_spk,
        "high_resolution": model.high_resolution,
    }.items():
        entry = proto.metadata_props.add()
        entry.key, entry.value = key, str(value)
    onnx.save(proto, str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=sorted(MODELS), default="sortformer-4spk-v2")
    parser.add_argument("--nemo", help="a local .nemo file; the default downloads it")
    parser.add_argument("--out", default="out", help="output directory")
    parser.add_argument("--audio", nargs="*", help="16 kHz audio files for the parity check")
    args = parser.parse_args()

    import torch
    from huggingface_hub import hf_hub_download
    from nemo.collections.asr.models import SortformerEncLabelModel

    repo, filename = MODELS[args.model]
    nemo_path = args.nemo or hf_hub_download(repo_id=repo, filename=filename)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / filename.replace(".nemo", ".onnx")

    audio = load_audio_60s(args.audio)
    model = SortformerEncLabelModel.restore_from(nemo_path, map_location="cpu").eval()
    print(f"model {args.model}: {model.sortformer_modules.n_spk} voices, "
          f"high_resolution={model.high_resolution}, audio {len(audio) / 16000:.1f} s")
    assert model.sortformer_modules.n_spk == 4 and not model.high_resolution

    # The references come first: the export changes the modules of the model.
    reference = {}
    for name, cfg in SETTINGS.items():
        set_streaming(model, cfg)
        _, probs = model.diarize(audio=[audio], sample_rate=16000, batch_size=1,
                                 include_tensor_outputs=True, verbose=False)
        reference[name] = probs[0].float().cpu().numpy().reshape(-1, 4)
    with torch.no_grad():
        feats, lengths = model.preprocessor(input_signal=torch.from_numpy(audio)[None],
                                            length=torch.tensor([len(audio)]))
    theirs = feats[0, :, :int(lengths[0])].T.numpy()
    ours = log_mel(audio)
    failures = []
    mel_diff = np.abs(theirs - ours[:len(theirs)]).max()
    print(f"mel front-end: frames {theirs.shape[0]} vs {ours.shape[0]}, max abs diff {mel_diff:.3e} "
          f"(limit {MEL_MAX_DIFF:.0e})")
    if theirs.shape != ours.shape or not mel_diff <= MEL_MAX_DIFF:
        failures.append(f"mel front-end: shape {ours.shape} vs {theirs.shape}, max abs diff {mel_diff:.3e}")

    set_streaming(model, SETTINGS["offline"])
    export_step(model, onnx_path)
    add_metadata(onnx_path, model)
    print(f"exported {onnx_path} ({onnx_path.stat().st_size / 1e6:.0f} MB)")

    for name, cfg in SETTINGS.items():
        diarizer = SortformerDiarizer.from_path(str(onnx_path), cfg)
        activity, _ = diarizer.activity(audio, 16000)
        # The same loop on the features of NeMo shows how much of the difference the mel front-end causes.
        from_nemo = diarizer.activity_from_features(theirs.astype(np.float32))
        for label, result in (("numpy mel", activity), ("NeMo mel", from_nemo)):
            check = f"parity {name} ({label})"
            if result.shape != reference[name].shape:
                failures.append(f"{check}: shape {result.shape} vs {reference[name].shape}")
                continue
            diff = np.abs(result - reference[name])
            frame, voice = np.unravel_index(diff.argmax(), diff.shape)
            flipped = int(((result > 0.5) != (reference[name] > 0.5)).sum())
            print(f"{check}: frames {result.shape[0]} vs {reference[name].shape[0]}, "
                  f"max abs diff {diff.max():.3e} at frame {frame} voice {voice} (limit {ACTIVITY_MAX_DIFF:.0e}), "
                  f"mean abs diff {diff.mean():.3e}, frames with diff above 0.01: {int((diff.max(axis=1) > 0.01).sum())}, "
                  f"cells above 0.5 that differ {flipped}")
            if not diff.max() <= ACTIVITY_MAX_DIFF or flipped:
                failures.append(f"{check}: max abs diff {diff.max():.3e}, {flipped} cells cross 0.5")

    if failures:
        raise SystemExit("parity FAILED:\n" + "\n".join(failures))
    print("parity passed: every check is inside its limit")


if __name__ == "__main__":
    main()
