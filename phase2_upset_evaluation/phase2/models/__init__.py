"""Phase-2 float-twin model plugins.

Each plugin is a factory returning an ``nn.Sequential`` of float32
Conv2d/Linear/ReLU/MaxPool2d/Flatten layers (no Requantize) whose
pre-activation shapes match the Phase-1 fault library. At least two
architectures are wired to prove the framework is model-agnostic (constraint
#1).
"""
