__version__ = 3.0

import os

path = os.path.dirname(os.path.abspath(__file__))
_resources_dir = os.path.join(path, "resources")
if os.path.isdir(_resources_dir):
    os.environ.setdefault("PUFFERLIB_RESOURCES_DIR", _resources_dir)

# Silence noisy dependencies
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

# Silence noisy packages
import sys

original_stdout = sys.stdout
original_stderr = sys.stderr
sys.stdout = open(os.devnull, "w")
sys.stderr = open(os.devnull, "w")
try:
    import gymnasium  # noqa: F401
    import pygame  # noqa: F401
except ImportError:
    pass
sys.stdout.close()
sys.stderr.close()
sys.stdout = original_stdout
sys.stderr = original_stderr

from pufferlib.pufferlib import *
