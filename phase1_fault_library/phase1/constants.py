"""Numeric format + default-config constants for Phase 1 SA work.

These values are load-bearing across RTL parameters and Python driver code;
any change here must be mirrored in the Verilog `parameter` defaults.
"""

IN_BITS = 8
ACC_BITS = 32

INT8_MIN = -(1 << (IN_BITS - 1))
INT8_MAX = (1 << (IN_BITS - 1)) - 1
INT32_MIN = -(1 << (ACC_BITS - 1))
INT32_MAX = (1 << (ACC_BITS - 1)) - 1

DEFAULT_PE_ROWS = 4
DEFAULT_PE_COLS = 4
