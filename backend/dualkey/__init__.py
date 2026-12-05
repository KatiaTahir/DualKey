"""DualKey backend package.

Memory fix: PyTorch's oneDNN (MKL-DNN) CPU backend builds and caches a new compiled kernel for every new input
shape. Voice clips have a different length on every attempt, so ECAPA and AASIST made the server grow by about 10 MB
per login attempt without limit (1.8 GB -> 4.3 GB over 250 attempts). Turning oneDNN off gives identical embeddings
and scores and stops the growth. The cache cap is a second guard for anything that still uses oneDNN. Both must be set
before torch runs any model, which is why they live here.
"""
import os

os.environ.setdefault("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "16")

try:
    import torch as _torch

    _torch.backends.mkldnn.enabled = False
except ImportError:   # tooling that imports only the light modules
    pass
