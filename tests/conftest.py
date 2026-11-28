"""Run the tests with the ATen CPU kernels workloads capture with (``cpu_capability``).

ATen selects its kernels when torch loads, so the variable is set before any test imports torch.
"""

import os

os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")
