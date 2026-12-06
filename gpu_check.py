"""Phase 0 check: confirms Modal can start a T4 GPU container with PyTorch + CUDA.

Run from the VS Code terminal (with .venv active):
    modal run gpu_check.py
"""
import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "torchvision")
app = modal.App("gpu-check", image=image)


@app.function(gpu="T4", timeout=600)
def check():
    import platform
    import torch

    print("Python:", platform.python_version())
    print("Torch:", torch.__version__, "| CUDA:", torch.version.cuda)
    print("GPU available:", torch.cuda.is_available())
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
    x = torch.randn(4096, 4096, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print("Matmul OK, finite:", bool(torch.isfinite(y).all()))


@app.local_entrypoint()
def main():
    check.remote()
