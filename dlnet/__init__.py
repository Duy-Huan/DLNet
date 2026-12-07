"""DLNet: auto-design deep learning baselines from data (see agent.md)."""

__version__ = "2.3.0"

# a torch build chosen for this machine by `dlnet env setup` goes first, before anything imports torch
from . import envsetup as _envsetup

_envsetup.activate()
