# Third-party notices

## mamba.py and pscan.py

`mamba.py` and `pscan.py` are adapted from the pure-PyTorch implementation in
[alxndrTL/mamba.py](https://github.com/alxndrTL/mamba.py), created by Alexandre
Torres-Leguet. That project is distributed under the MIT License. Its complete
license text is preserved in `licenses/alxndrTL-mamba-MIT.txt`.

Local changes include import-path adjustment, integration with MEFlow, and use
with the project-specific two-dimensional cross-scan wrapper.

The upstream project states that its implementation follows the structure of
the official [Mamba](https://github.com/state-spaces/mamba) implementation and
[mamba-minimal](https://github.com/johnma2006/mamba-minimal).

## mamba_2d_crossscan.py

`mamba_2d_crossscan.py` is a project-specific pure-PyTorch wrapper. Its
four-direction scan strategy is inspired by
[VMamba](https://github.com/MzeroMiko/VMamba), which is distributed under the
MIT License. The wrapper does not copy or invoke VMamba's CUDA/Triton CrossScan
implementation; it constructs directional sequences through flattening,
flipping, and spatial transposition and processes them with the local Mamba
module.

Third-party components remain subject to their respective licenses. The root
MEFlow license applies to original project code and modifications where
permitted.
