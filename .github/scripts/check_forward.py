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

"""Check an installed MHR and compare with TorchScript when available.

Usage: python check_forward.py

Run it from the directory where mhr-download-assets extracted ./assets, so
that MHR.from_files() finds the assets the way it does for users.
"""

from pathlib import Path

import torch
from mhr.io import RIG_FILE_NAME, get_default_asset_folder

_HAS_TORCHSCRIPT = hasattr(torch.jit, "load")

# A wrong PyMomentum build gives offsets of centimeters; matching builds stay
# below 1e-3 cm.
MAX_OFFSET_CM = 1e-2


def main() -> None:
    torch.manual_seed(0)
    batch_size = 16
    identity = 0.8 * torch.randn(batch_size, 45)
    pose = 0.2 * (torch.rand(batch_size, 204) - 0.5)
    expression = 0.3 * torch.randn(batch_size, 72)

    assets = get_default_asset_folder(RIG_FILE_NAME)
    converted = (assets / RIG_FILE_NAME).is_file()
    if converted:
        from mhr import MHR
    else:
        # The pip jobs exercise PyMomentum with the original FBX assets.
        from mhr.mhr import MHR

        assets = get_default_asset_folder()

    print(f"assets {assets}")
    model = MHR.from_files(device=torch.device("cpu"), lod=1)
    inputs = identity, pose, expression
    with torch.no_grad():
        verts, skeleton = model(*inputs)
    print(f"vertices {tuple(verts.shape)}")
    if not torch.isfinite(verts).all() or not torch.isfinite(skeleton).all():
        raise SystemExit("MHR returned non-finite values")

    path = assets / "mhr_model.pt"
    if _HAS_TORCHSCRIPT and (not converted or path.is_file()):
        _compare_with_torchscript(path, inputs, verts)


if _HAS_TORCHSCRIPT:

    @torch.no_grad()
    def _compare_with_torchscript(
        path: Path, inputs: tuple, verts: torch.Tensor
    ) -> None:
        reference = torch.jit.load(str(path))
        verts_ref, _ = reference(*inputs)
        offset = (verts - verts_ref).abs()
        print(
            f"offset from TorchScript: mean {offset.mean():.3g} cm, "
            f"max {offset.max():.3g} cm"
        )
        if offset.max() >= MAX_OFFSET_CM:
            raise SystemExit("MHR does not match the TorchScript model")


if __name__ == "__main__":
    main()
