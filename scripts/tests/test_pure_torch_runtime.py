# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""`from mhr import MHR` on the real assets, without PyMomentum.

Set MHR_TEST_ASSETS to the release asset folder. Evaluate LOD 1 in a fresh
interpreter without PyMomentum, converting the FBX assets if needed. Compare
with PyMomentum and TorchScript when available.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ASSETS = os.environ.get("MHR_TEST_ASSETS")
_HAS_TORCHSCRIPT = hasattr(torch.jit, "load")

_RUN_WITHOUT_PYMOMENTUM = """
import sys
sys.modules["pymomentum"] = None
import torch
from mhr import MHR

converted, inputs, output = sys.argv[1:]
model = MHR.from_files(converted, device="cpu", lod=1)
with torch.no_grad():
    vertices, skeleton = model(*torch.load(inputs))
torch.save((vertices, skeleton, sorted(model.state_dict())), output)
"""


@pytest.fixture(scope="module")
def pure_result(tmp_path_factory):
    if ASSETS is None:
        pytest.skip("set MHR_TEST_ASSETS to the asset folder")
    tmp_path = tmp_path_factory.mktemp("pure")
    assets = Path(ASSETS).resolve()
    converted = assets
    if not all((assets / name).is_file() for name in ("rig.npz", "lod1.npz")):
        reason = "For rig.npz and lod1.npz, run mhr-download-assets --lod 1"
        if not (assets / "lod1.fbx").is_file():
            pytest.skip(reason)
        pytest.importorskip("pymomentum.geometry", reason=reason)
        from scripts.convert_assets import convert_assets

        convert_assets(assets, tmp_path, [1], "test")
        converted = tmp_path

    generator = torch.Generator().manual_seed(0)
    inputs = (
        0.8 * torch.randn(16, 45, generator=generator),
        0.2 * (torch.rand(16, 204, generator=generator) - 0.5),
        0.3 * torch.randn(16, 72, generator=generator),
    )
    torch.save(inputs, tmp_path / "inputs.pt")
    subprocess.run(
        [
            sys.executable,
            "-c",
            _RUN_WITHOUT_PYMOMENTUM,
            str(converted),
            str(tmp_path / "inputs.pt"),
            str(tmp_path / "output.pt"),
        ],
        check=True,
        cwd=tmp_path,
    )
    vertices, skeleton, state_keys = torch.load(tmp_path / "output.pt")
    return inputs, vertices, skeleton, state_keys


def test_pure_pytorch_model(pure_result) -> None:
    _, vertices, skeleton, _ = pure_result
    assert vertices.shape == (16, 18439, 3)
    assert skeleton.shape == (16, 127, 8)
    assert torch.isfinite(vertices).all()
    assert torch.isfinite(skeleton).all()


def test_matches_pymomentum(pure_result) -> None:
    if not (Path(ASSETS) / "lod1.fbx").is_file():
        pytest.skip("the converted bundles do not include the FBX model")
    pytest.importorskip("pymomentum.geometry")
    from mhr.mhr import MHR as PyMomentumMHR

    inputs, vertices, skeleton, state_keys = pure_result
    reference = PyMomentumMHR.from_files(ASSETS, device=torch.device("cpu"), lod=1)
    with torch.no_grad():
        reference_vertices, reference_skeleton = reference(*inputs)

    # The same tolerance as the PyTorch rig parity test, in cm.
    torch.testing.assert_close(vertices, reference_vertices, atol=1e-3, rtol=0)
    torch.testing.assert_close(skeleton, reference_skeleton, atol=1e-3, rtol=0)
    # Checkpoints of either model load into the other.
    assert state_keys == sorted(reference.state_dict())


if _HAS_TORCHSCRIPT:

    def test_matches_torchscript(pure_result) -> None:
        inputs, vertices, _, _ = pure_result
        path = Path(ASSETS) / "mhr_model.pt"
        if not path.is_file() and not (Path(ASSETS) / "lod1.fbx").is_file():
            pytest.skip("the converted bundles do not include mhr_model.pt")
        scripted = torch.jit.load(str(path))
        with torch.no_grad():
            scripted_vertices, _ = scripted(*inputs)
        torch.testing.assert_close(vertices, scripted_vertices, atol=1e-3, rtol=0)
