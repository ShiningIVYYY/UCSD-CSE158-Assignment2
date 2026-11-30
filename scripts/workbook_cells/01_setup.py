# Shared setup. Each section below re-imports what it needs, so sections can also be run on their own.
import sys, os, warnings, platform
sys.path.insert(0, os.path.abspath("."))
warnings.filterwarnings("ignore", message=".*encountered in matmul")   # spurious BLAS warning on some platforms
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display, Markdown
from src.data import build_dataset

SEED = 158
ds = build_dataset()
print(ds)
assert ds.split_hash == "d7de5bf460aa", "not the team's frozen split"
print(f"python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | torch {torch.__version__} | "
      f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
