"""The redimnet-b2 weights are read from the OpenVoiceOS-Model-Exports org."""
from speakeronnx import MODEL_REGISTRY


def test_redimnet_repo_in_exports_org():
    assert MODEL_REGISTRY["redimnet-b2"].hf_repo == "OpenVoiceOS-Model-Exports/redimnet-b2-vox2-onnx"
