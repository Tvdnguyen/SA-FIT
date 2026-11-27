"""Stage 2 of the framework and the network side of the assessment.

The networks (``models``), their INT8 calibration (``calibrate``), the test
inputs (``dataset``) and ``seuline``, which draws live register-cycles of a
layer and evaluates every single-bit upset of each on the INT8 chain of the
network.
"""
