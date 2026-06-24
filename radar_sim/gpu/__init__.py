"""GPU-accelerated IQ-level phased array radar simulation using NVIDIA Warp + PyTorch.

Modules:
  - array_gpu: Warp kernels for beam steering and array factor
  - channel_gpu: Warp kernels for per-element channel simulation
  - waveform_gpu: PyTorch GPU waveform generation
  - receiver_gpu: torch.fft + Warp CFAR for radar receive processing
  - interference_gpu: IQ-level cross-radar interference
  - pipeline_gpu: Full 4-radar simulation orchestrator
"""

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.complex64

# GPU properties are reported lazily on first access via get_gpu_info(), so that
# importing this package does not trigger CUDA initialization or stdout output
# (important for unit tests and CPU-only environments).
_GPU_INFO_PRINTED = False


def get_gpu_info() -> str:
    """Return a one-line description of the active GPU device.

    Safe to call in CPU-only environments. The result is printed once on first
    call to preserve the previous import-time diagnostic behavior.
    """
    global _GPU_INFO_PRINTED
    if not _GPU_INFO_PRINTED:
        _GPU_INFO_PRINTED = True
        if DEVICE.type == "cuda":
            print(f"[gpu] Using device: {DEVICE}")
            print(f"[gpu] GPU: {torch.cuda.get_device_name(0)}")
            print(f"[gpu] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print(f"[gpu] Using device: {DEVICE} (CUDA not available)")
    return str(DEVICE)
