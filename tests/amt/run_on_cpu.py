"""Run a script with Apple's MPS backend hidden, so that pick_device() and the Trainer stay on the CPU.

python tests/amt/run_on_cpu.py <script> <arguments>
"""

import runpy
import sys

import torch

import drumgen.ar.train  # noqa: F401  (imports transformers and peft, which fail to import once MPS is patched out)

if __name__ == "__main__":
    torch.backends.mps.is_available = lambda: False
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")  # spawned DataLoader workers re-import the script itself
