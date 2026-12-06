# Why Do Residual Networks Work?

An experimental investigation of network degradation, gradient propagation and
deep-network trainability (He et al., CVPR 2016, arXiv:1512.03385), on CIFAR-10,
CIFAR-100 and SVHN.

Training runs on Modal (cloud GPUs); this laptop is used for code, analysis and the report.

## Setup (Windows, VS Code)
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements-local.txt
    modal setup
    modal run gpu_check.py
