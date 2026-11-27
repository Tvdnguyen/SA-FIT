"""Dataflow plugins. Each module here registers one `DataflowPlugin`
implementation; the high-level operators (gemm/conv2d/linear/model_runner)
import the plugin instance by short name (`WS`, `IS`, `OS`).
"""

from .base import DataflowPlugin
from .input_stationary import IS
from .output_stationary import OS
from .ws import WS

__all__ = ["DataflowPlugin", "WS", "IS", "OS"]
