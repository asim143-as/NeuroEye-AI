"""MedSight v2 - Dual-disease AI-powered medical image analysis assistant (educational project)."""
import os

# Avoid Windows Anaconda MKL + PyTorch OpenMP duplicate runtime aborts.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "2.0.0"
