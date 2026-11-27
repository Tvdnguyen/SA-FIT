"""Our CIFAR-10 AlexNet topology in the Brevitas recipe of SFI4NN_01 (Int8 per tensor), exported QCDQ, untrained:
the time of one ONNX Runtime inference depends on the graph, not on the weights' values."""
import os

import brevitas.nn as qnn
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from brevitas.export import export_onnx_qcdq
from brevitas.quant import Int8ActPerTensorFloat, Int8Bias, Int8WeightPerTensorFixedPoint

torch.set_num_threads(1)
nb_bits = 8


def conv(i, o, k, s=1, p=0):
    return qnn.QuantConv2d(i, o, kernel_size=k, stride=s, padding=p, weight_quant=Int8WeightPerTensorFixedPoint,
                           weight_bit_width=nb_bits, bias=False, bias_quant=Int8Bias, output_bit_width=nb_bits,
                           output_quant=Int8ActPerTensorFloat, return_quant_tensor=True)


def relu():
    return qnn.QuantReLU(bit_width=nb_bits, output_bit_width=nb_bits, output_quant=Int8ActPerTensorFloat,
                         return_quant_tensor=True)


class QuantAlexNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant_input = qnn.QuantIdentity(bit_width=nb_bits, output_bit_width=nb_bits, output_quant=Int8ActPerTensorFloat,
                                             return_quant_tensor=True)
        self.conv1, self.relu1, self.pool1 = conv(3, 64, 11, 4, 5), relu(), nn.MaxPool2d(2, 2)
        self.conv2, self.relu2, self.pool2 = conv(64, 192, 5, 1, 2), relu(), nn.MaxPool2d(2, 2)
        self.conv3, self.relu3 = conv(192, 384, 3, 1, 1), relu()
        self.conv4, self.relu4 = conv(384, 256, 3, 1, 1), relu()
        self.conv5, self.relu5, self.pool5 = conv(256, 256, 3, 1, 1), relu(), nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.fc = qnn.QuantLinear(256, 10, weight_quant=Int8WeightPerTensorFixedPoint, weight_bit_width=nb_bits, bias=False,
                                  bias_quant=Int8Bias, output_bit_width=nb_bits, output_quant=Int8ActPerTensorFloat,
                                  return_quant_tensor=True)

    def forward(self, x):
        x = self.quant_input(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.relu3(self.conv3(x))
        x = self.relu4(self.conv4(x))
        x = self.pool5(self.relu5(self.conv5(x)))
        return self.fc(self.flatten(x))


m = QuantAlexNet().eval()
with torch.no_grad():
    m(torch.randn(8, 3, 32, 32))
out = "results/cifar/8bits_results"
os.makedirs(out, exist_ok=True)
for tag in ("qcdq", "faulty_qcdq"):
    export_onnx_qcdq(m, args=torch.randn(1, 3, 32, 32), export_path=f"{out}/8bits_AlexNet_CIFAR_cifar_{tag}.onnx", opset_version=13)
print("exported", [(i.name, list(i.dims)) for i in onnx.load(f"{out}/8bits_AlexNet_CIFAR_cifar_qcdq.onnx").graph.initializer if len(i.dims) > 0])
