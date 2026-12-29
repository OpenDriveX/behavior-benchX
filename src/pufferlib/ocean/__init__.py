import importlib.util

from .environment import *

if importlib.util.find_spec("torch") is not None:
    from .torch import Policy as Policy

    try:
        from .torch import Recurrent as Recurrent
    except Exception:
        Recurrent = None
