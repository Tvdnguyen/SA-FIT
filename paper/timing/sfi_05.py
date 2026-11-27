import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import brevitas
import brevitas.nn as qnn
from brevitas.quant import Int8WeightPerTensorFixedPoint
from brevitas.quant import Int8ActPerTensorFloat
from brevitas.quant.scaled_int import Int8Bias
from brevitas.quant import Int8Bias
from brevitas.nn import QuantLinear
from brevitas.export import export_qonnx
from brevitas.export import export_onnx_qcdq

import torchvision
import torchvision.transforms as transforms
from torchvision import datasets

import onnx
import onnx.numpy_helper as numpy_helper
import onnxruntime as ort
import onnxoptimizer

import tqdm
from tqdm import tqdm

import random
from random import sample

import numba
from numba import set_num_threads

import numpy as np
import time
import math
import itertools
import gc
import os
# Limit CPU threads for ONNXRuntime
num_cpu_threads = 1

os.environ["OMP_NUM_THREADS"] = f"{num_cpu_threads}"
os.environ["MKL_NUM_THREADS"] = f"{num_cpu_threads}"
os.environ["OPENBLAS_NUM_THREADS"] = f"{num_cpu_threads}"
set_num_threads(num_cpu_threads)
# Quantization bit-width (data format)
num_bits = 8

# Number of images to test
num_images = 100

# Model and dataset configuration
model_name = 'LeNet'
dataset_name = 'EMNIST'
variant = 'digits'  # Options: 'digits', 'letters', 'balanced', 'byclass'

# Quantization scale factors for each layer
# These factors are used to convert between floating-point and quantized integer values
##############################################################################################################################################
### !! IMPORTANT !! You must copy/paste the scale factors from ../results/digits/8bits_results/8bits_LeNet_EMNIST_digits_scales_factor.txt ###
##############################################################################################################################################
scale_factors = [0.020597949624061584, 0.027055880054831505, 0.013326766900718212, 0.013326766900718212, 0.04299512133002281, 0.021359408274292946, 0.021359408274292946, 0.021359408274292946, 0.06426960974931717, 0.03197810426354408, 0.06534747034311295, 0.03247663378715515, 0.06943860650062561]
import ast
scale_factors = ast.literal_eval(open(f"results/{variant}/{num_bits}bits_results/{num_bits}bits_{model_name}_{dataset_name}_{variant}_scales_factor.txt").read())

# Number of faults to inject per layer and per bit position
# These values are provided by the SFI4NN tool
num_faults_per_layer_bit = [[63, 48, 29, 16, 9, 5, 3, 2],
[67, 51, 30, 16, 9, 5, 3, 2],
[67, 51, 30, 16, 9, 5, 3, 2],
[65, 49, 29, 16, 9, 5, 3, 2],
[65, 50, 30, 16, 9, 5, 3, 2],
[65, 50, 30, 16, 9, 5, 3, 2],
[58, 46, 28, 16, 9, 5, 3, 2],
[58, 46, 28, 16, 9, 5, 3, 2],
[44, 36, 24, 15, 8, 5, 3, 2],
[44, 36, 24, 15, 8, 5, 3, 2],
[38, 32, 23, 14, 8, 5, 3, 2],
[38, 32, 23, 14, 8, 5, 3, 2],
[9, 9, 8, 7, 5, 4, 2, 2]]

# Number of parameters (activation values) per layer (D-LeNet architecture)
num_params_per_layer = [784, 4704, 4704, 1176, 1600, 1600, 400, 400, 120, 120, 84, 84]

# Number of output classes based on EMNIST variant
num_output_classes = 0

if variant == 'digits':
    num_output_classes = 10
    num_params_per_layer.append(num_output_classes)
elif variant == 'letters':
    num_output_classes = 26
    num_params_per_layer.append(num_output_classes)
elif variant == 'balanced':
    num_output_classes = 47
    num_params_per_layer.append(num_output_classes)
elif variant == 'byclass':
    num_output_classes = 62
    num_params_per_layer.append(num_output_classes)

print("Parameters per layer:", num_params_per_layer)

batch_size = 64
# Define transformations for EMNIST dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  # Normalization for EMNIST (similar to MNIST)
])

# Load EMNIST dataset with selected variant
emnist_dataset = datasets.MNIST(root='/speed-scratch/n_trinh2/Framework_thesis/data', train=True, download=False, transform=transform)

testset = datasets.MNIST(root='/speed-scratch/n_trinh2/Framework_thesis/data', train=False, download=False, transform=transform)

testloader = torch.utils.data.DataLoader(
    testset, 
    batch_size=batch_size, 
    shuffle=False, 
    num_workers=2
)
# Session options to limit CPU threads
session_options = ort.SessionOptions()
session_options.intra_op_num_threads = num_cpu_threads  # Limit intra-op parallelism
session_options.inter_op_num_threads = num_cpu_threads  # Limit inter-op parallelism

# Load reference ONNX model
onnx_ref_model_path = f"results/{variant}/{num_bits}bits_results/{num_bits}bits_{model_name}_{dataset_name}_{variant}_qcdq.onnx"
onnx_ref_model = onnx.load(onnx_ref_model_path)
ort_ref_session = ort.InferenceSession(onnx_ref_model_path, sess_options=session_options)

# Path for faulty ONNX model (will be used for partial inference)
onnx_faulty_model_path = f"results/{num_bits}bits_results/{num_bits}bits_{model_name}_{dataset_name}_{variant}_faulty_qcdq.onnx"
def int_to_sfixed(n, num_bits):
    """
    Convert integer to binary representation (signed fixed-point).
    
    Args:
        n: Integer value to convert
        num_bits: Number of bits in representation
        
    Returns:
        Binary string representation
    """
    return format(n & (2**num_bits - 1), f"0{num_bits}b")

def sfixed_to_int(binary_repr, num_bits):
    """
    Convert binary representation to signed integer.
    
    Args:
        binary_repr: Binary string representation
        num_bits: Number of bits in representation
        
    Returns:
        Signed integer value
    """
    decimal_value = int(binary_repr, 2)
    # Handle two's complement for negative numbers
    if binary_repr[0] == '1':
        adjustment = 2**num_bits
        decimal_value -= adjustment
    return decimal_value

def bitflip(binary_repr, bit_position, num_bits):
    """
    Flip a bit at specified position in binary representation.
    
    Args:
        binary_repr: Binary string representation
        bit_position: Position of bit to flip (0 = MSB)
        num_bits: Total number of bits
        
    Returns:
        Binary string with flipped bit
    """
    flipped_bit = '1' if binary_repr[bit_position] == '0' else '0'
    flipped_binary = (binary_repr[:bit_position] + 
                      flipped_bit + 
                      binary_repr[bit_position + 1:])
    return flipped_binary

def inject_SEU(n, bit_position, num_bits):
    """
    Inject Single Event Upset (SEU) - single bit-flip fault.
    
    Args:
        n: Original integer value
        bit_position: Position of bit to flip
        num_bits: Number of bits in representation
        
    Returns:
        Tuple of (faulty_value, sign_bit, original_bit_value)
    """
    binary_repr = int_to_sfixed(n, num_bits)
    sign_bit = binary_repr[0]
    original_bit_value = binary_repr[bit_position]
    faulty_binary = bitflip(binary_repr, bit_position, num_bits)
    faulty_value = sfixed_to_int(faulty_binary, num_bits)
    return faulty_value, sign_bit, original_bit_value

def set_bit_to_zero(binary_data, bit_position):
    """
    Set a specific bit to zero.
    
    Args:
        binary_data: Binary string representation
        bit_position: Position of bit to set to zero
        
    Returns:
        Modified binary string
    """
    modified_value = int(binary_data, base=2) & ~(1 << int(bit_position))
    result = bin(modified_value)[2:].zfill(len(binary_data))
    return result

def set_bit_to_one(binary_data, bit_position):
    """
    Set a specific bit to one.
    
    Args:
        binary_data: Binary string representation
        bit_position: Position of bit to set to one
        
    Returns:
        Modified binary string
    """
    modified_value = int(binary_data, base=2) | (1 << int(bit_position))
    result = bin(modified_value)[2:].zfill(len(binary_data))
    return result
def VANDOR_bit_accurate(n, bit_position, num_bits, num_protected_bits):
    """
    VANDOR (Value-based ANomaly DetectOR) fault tolerance technique.
    Masks faults in most significant bits by restoring sign extension.
    
    Args:
        n: Original value
        bit_position: Position where fault occurred
        num_bits: Total number of bits
        num_protected_bits: Number of MSBs protected by VANDOR
        
    Returns:
        Corrected value after VANDOR application
    """
    binary_repr = int_to_sfixed(n, num_bits)
    sign_bit = binary_repr[0]
    
    # Sign bit fault - no correction
    if bit_position == 0:
        corrected_binary = binary_repr
    # Fault in protected MSBs - restore sign extension
    elif 1 <= bit_position <= (num_protected_bits - 1):
        if sign_bit == '0':
            corrected_binary = set_bit_to_zero(binary_repr, num_bits - 1 - bit_position)
        else:
            corrected_binary = set_bit_to_one(binary_repr, num_bits - 1 - bit_position)
    # Fault in unprotected LSBs - fault propagates
    else:
        corrected_binary = bitflip(binary_repr, bit_position, num_bits)

    corrected_value = sfixed_to_int(corrected_binary, num_bits)
    return corrected_value

# Test VANDOR function
for i in range(8):
    VANDOR_bit_accurate(110, i, 8, 4)
    
def TMR_bit_accurate(n, bit_position, num_bits, num_protected_bits):
    """
    TMR (Triple Modular Redundancy) simulation.
    Masks faults in protected MSBs through voting mechanism.
    
    Args:
        n: Original value
        bit_position: Position where fault occurred
        num_bits: Total number of bits
        num_protected_bits: Number of MSBs protected by TMR
        
    Returns:
        Corrected value after TMR application
    """
    binary_repr = int_to_sfixed(n, num_bits)
    
    # Fault in protected bits - masked by TMR
    if 0 <= bit_position <= (num_protected_bits - 1):
        corrected_binary = binary_repr
    # Fault in unprotected bits - fault propagates
    else:
        corrected_binary = bitflip(binary_repr, bit_position, num_bits)
    
    corrected_value = sfixed_to_int(corrected_binary, num_bits)
    return corrected_value
def run_inference(ort_session, input_tensor):

    """
    Run inference on ONNX model using ONNXRuntime.
    
    Args:
        ort_session: ONNXRuntime inference session
        input_tensor: Input tensor (torch.Tensor)
        
    Returns:
        Model output
    """

    # Add batch dimension if needed
    if len(input_tensor.shape) == 3:
        input_tensor = input_tensor.unsqueeze(0)
    
    # Prepare input dictionary for ONNX
    ort_inputs = {ort_session.get_inputs()[0].name: input_tensor.numpy()}
    
    # Run inference
    ort_outputs = ort_session.run(None, ort_inputs)
    return ort_outputs

def get_boolean_layer_table(model_path, activation_types, other_types):

    """
    Generate a boolean table indicating layer types.
    
    This function categorizes each layer as either an activation layer (ReLU, MaxPool, Flatten)
    or a computational layer (Conv, Fully Connected).
    
    Args:
        model_path (str): Path to ONNX model file
        activation_types (list): List of activation layer types to mark as True
        other_types (list): List of computational layer types to mark as False
    
    Returns:
        list: Boolean array where True = activation layer, False = computational layer
    """
    
    # Load ONNX model
    model = onnx.load(model_path)
    graph = model.graph

    # Initialize boolean table
    boolean_table = []
    boolean_table.append(False)  # First layer is always computational
    
    # Iterate through all layers/nodes in the model
    for idx, node in enumerate(graph.node):
        if node.op_type in activation_types:
            boolean_table.append(True)  # Activation layer (ReLU, MaxPool, Flatten)
        elif node.op_type in other_types:
            boolean_table.append(False)  # Computational layer (Conv, Fully Connected)

    return boolean_table

# Define layer types for categorization
activation_types = ['Relu', 'MaxPool', 'AveragePool', 'Flatten']
other_types = ['Conv', 'MatMul']

# Generate boolean encoding array for layers
layer_encoding_array = get_boolean_layer_table(
    onnx_ref_model_path, 
    activation_types, 
    other_types
)
# Calculate total parameters and possible faults
total_num_params = sum(num_params_per_layer)
total_exhaustive_faults = total_num_params * num_bits

# Flatten nested fault list and calculate total faults to inject
flattened_faults = [fault for layer_faults in num_faults_per_layer_bit for fault in layer_faults]
total_num_faults = sum(flattened_faults)

# Extract model input information
input_info = onnx_ref_model.graph.input
for input_tensor in input_info:
    shape = [dim.dim_value for dim in input_tensor.type.tensor_type.shape.dim]
num_input_features = shape[2] * shape[3]

# Extract layer names and shapes from model initializers (weights/biases)
layer_names = []
layer_shapes = []
for initializer in onnx_ref_model.graph.initializer:
    if len(initializer.dims) > 0:  # Skip empty tensors
        layer_names.append(initializer.name)
        layer_shapes.append(initializer.dims)

# Extract layer names for activations (including activation functions and pooling)
activation_layer_names = []

# Dictionary to map layer types
layer_types = {
    'Conv': 'Conv',
    'Relu': 'Relu',
    'MaxPool': 'MaxPool',
    'AveragePool': 'AveragePool',
    'Flatten': 'Flatten',
    'MatMul': 'MatMul'
}

# Iterate through graph nodes (activation layers, pooling, etc.)
for node in onnx_ref_model.graph.node:
    # Filter to keep only relevant layers
    if any(layer_type in node.op_type for layer_type in layer_types.values()):
        activation_layer_names.append(node.name)

# Define shapes of activation tensors for each layer (D-LeNet architecture)
activation_layer_shapes = [
    [1, 1, 28, 28],      # Input
    [1, 1, 28, 28],      # After first conv
    [1, 6, 28, 28],      # After ReLU
    [1, 6, 28, 28],      # After second conv
    [1, 6, 14, 14],      # After MaxPool
    [1, 16, 10, 10],     # After third conv
    [1, 16, 10, 10],     # After ReLU
    [1, 16, 5, 5],       # After MaxPool
    [1, 400],            # After Flatten
    [1, 120],            # After first FC
    [1, 120],            # After ReLU
    [1, 84],             # After second FC
    [1, 84],             # After ReLU
    [1, num_output_classes]  # Output
]

# Analyze architecture
num_linear_layers = 0
num_conv_layers = 0
filter_sizes = []
neurons_per_linear_layer = []
num_channels = []
num_channels.append(layer_shapes[0][1])

for i in range(len(layer_shapes)):
    if len(layer_shapes[i]) > 2:
        num_conv_layers += 1
    else:
        num_linear_layers += 1
    
    # Extract convolutional layer info
    if len(layer_shapes[i]) == 4:
        filter_sizes.append((layer_shapes[i][2], layer_shapes[i][3]))
        num_channels.append(layer_shapes[i][0])
    
    # Extract linear layer info
    if len(layer_shapes[i]) == 2:
        neurons_per_linear_layer.append(layer_shapes[i][1])

neurons_per_linear_layer.append(layer_shapes[i][0])

# Calculate total number of layers (including activations and pooling)
total_num_layers = 1 + (num_conv_layers * 3) + (num_linear_layers * 2)
print(num_faults_per_layer_bit)
# Extract test images from dataset
input_images = []
for i in range(num_images):
    image, label = emnist_dataset[i]
    input_images.append(image)
# Set random seed for reproducibility
seed_value = 1
random.seed(seed_value)

# Calculate minimum fault indices per layer
fault_index_min = []
cumulative_index = 0
fault_index_min.append(cumulative_index)

for i in range(len(num_params_per_layer) - 1):
    cumulative_index += num_params_per_layer[i] * num_bits
    fault_index_min.append(cumulative_index)

del cumulative_index
gc.collect()

# Create directory for fault index files
directory_path = f"gen_faults/{num_bits}_bits/SFI4D/{variant}"

if not os.path.exists(directory_path):
    os.makedirs(directory_path)

# Check if fault indices already generated
check_file_path = f"gen_faults/{num_bits}_bits/SFI4D/{variant}/x_{len(num_params_per_layer)-1}_{num_bits-1}.txt"

if not os.path.exists(check_file_path):
    # Generate fault indices for each layer and bit position
    total_iterations = len(num_params_per_layer) * num_bits

    with tqdm(total=total_iterations, desc="Generating fault indices") as pbar:
        for layer_idx in range(len(num_params_per_layer)):
            for bit_idx in range(num_bits):
                fault_indices = []
                file_path = f"gen_faults/{num_bits}_bits/SFI4D/{variant}/x_{layer_idx}_{bit_idx}.txt"

                # Generate all possible fault indices for this layer and bit
                for param_idx in range(num_params_per_layer[layer_idx]):
                    fault_idx = fault_index_min[layer_idx] + (num_bits) * param_idx + bit_idx
                    fault_indices.append(fault_idx)
                
                # Shuffle indices randomly
                random.shuffle(fault_indices)

                try:
                    # Write shuffled indices to file
                    with open(file_path, 'w') as file:
                        file.write(f"{fault_indices}\n")
                except Exception as e:
                    print(f"Error writing to {file_path}: {e}")

                pbar.update(1)

    del total_iterations, fault_indices
    gc.collect()
else:
    print("Fault index files already generated.")
# Total number of faults injected
total_faults_injected = 0

# Faults injected per layer
faults_per_layer = [0] * total_num_layers

# Faults injected per bit position
faults_per_bit_position = [0] * num_bits

# Total number of errors detected
total_errors_detected = 0

# Errors detected per layer
errors_per_layer = [0] * total_num_layers

# Errors by sign and transition type
# Negative values: 0->1 
errors_negative_0to1 = [[0] * total_num_layers for _ in range(num_bits)]
# Negative values: 1->0 transitions
errors_negative_1to0 = [[0] * total_num_layers for _ in range(num_bits)]
# Positive values: 0->1 transitions
errors_positive_0to1 = [[0] * total_num_layers for _ in range(num_bits)]
# Positive values: 1->0 transitions
errors_positive_1to0 = [[0] * total_num_layers for _ in range(num_bits)]

# Errors detected per bit position
errors_per_bit_position = [0] * num_bits
# %%
injection_start_time = time.time()

file_counter = 0  # Counter for fault index file selection

# Calculate total faults (excluding first layer)
total_faults_to_inject = total_num_faults * num_images - (sum(num_faults_per_layer_bit[0]) * num_images)

with tqdm(total=total_faults_to_inject, desc='Fault injection progress') as pbar:

    ### ITERATE THROUGH TEST IMAGES ###
    for input_idx, input_image in enumerate(input_images):

        # Run reference inference for comparison
        ref_output = run_inference(ort_ref_session, input_image)
        golden_prediction = np.argmax(ref_output[0][0])

        ### LOOP THROUGH LAYERS AND BIT POSITIONS ###
        for layer_idx in range(total_num_layers):
            # Skip first layer (input layer - no faults injected)
            if layer_idx == 0:
                continue

            ### Execute inference up to current layer ###
            onnx_upto_model_path = f"results/{variant}/{num_bits}bits_results/Models_upTo/partial_model_up_to_layer_{layer_idx}.onnx"
            ort_upto_session = ort.InferenceSession(onnx_upto_model_path, sess_options=session_options)
            upto_output = run_inference(ort_upto_session, input_image)

            ### Load model to execute from current layer onwards ###
            onnx_from_model_path = f"results/{variant}/{num_bits}bits_results/Models_from/partial_model_from_layer_{layer_idx}.onnx"
            ort_from_session = ort.InferenceSession(onnx_from_model_path, sess_options=session_options)

            for bit_idx in range(num_bits):
                for fault_num in range(num_faults_per_layer_bit[layer_idx][bit_idx]):
                    
                    ### DETERMINE FAULT POSITION ###
                    file_path = f"gen_faults/{num_bits}_bits/SFI4D/{variant}/x_{layer_idx}_{bit_idx}.txt"
                    
                    # Read shuffled fault indices from file
                    with open(file_path, 'r') as file:
                        content = file.read()
                        content = content.strip("[] \n")
                        fault_list = list(map(int, content.split(',')))
                        fault_indices_array = np.array(fault_list)
                        del fault_list, content

                        # Calculate position within activation tensor
                        if len(activation_layer_shapes[layer_idx]) > 2:
                            # Convolutional layer activation (4D tensor: batch, channel, height, width)
                            channel = int((fault_indices_array[fault_num] - fault_index_min[layer_idx]) / 
                                        (num_params_per_layer[layer_idx] * num_bits) * 
                                        activation_layer_shapes[layer_idx][1])
                            
                            channel_min_idx = int(fault_index_min[layer_idx] + 
                                                (channel * (num_params_per_layer[layer_idx] * num_bits) / 
                                                 activation_layer_shapes[layer_idx][1]))
                            channel_max_idx = int(channel_min_idx + 
                                                ((num_params_per_layer[layer_idx] * num_bits) / 
                                                 activation_layer_shapes[layer_idx][1]) - 1)
                            
                            # Calculate spatial position within feature map
                            data_position = ((fault_indices_array[fault_num] - channel_min_idx) % 
                                           (activation_layer_shapes[layer_idx][2] * 
                                            activation_layer_shapes[layer_idx][3]))
                            row = int((data_position / (activation_layer_shapes[layer_idx][2] * 
                                                        activation_layer_shapes[layer_idx][3])) * 
                                     activation_layer_shapes[layer_idx][2])
                            col = int(data_position % activation_layer_shapes[layer_idx][3])
                            neuron_idx = 0

                            # Dequantize to integer, inject fault, then requantize
                            faulty_data = upto_output[0][0][channel][row][col] / scale_factors[layer_idx - 1]
                            faulty_data = int(faulty_data + 0.5) if faulty_data > 0 else int(faulty_data - 0.5)

                            ### INJECT FAULT ###
                            faulty_data_int, sign_bit, original_bit_value = inject_SEU(
                                faulty_data, bit_idx, num_bits
                            )
                            upto_output[0][0][channel][row][col] = faulty_data_int * scale_factors[layer_idx - 1]

                        else:
                            # Linear layer activation (2D tensor: batch, features)
                            channel = 0
                            row = 0
                            col = 0
                            neuron_idx = int((fault_indices_array[fault_num] - fault_index_min[layer_idx]) % 
                                           activation_layer_shapes[layer_idx][1])

                            # Dequantize to integer, inject fault, then requantize
                            faulty_data = upto_output[0][0][neuron_idx] / scale_factors[layer_idx - 1]
                            faulty_data = int(faulty_data + 0.5) if faulty_data > 0 else int(faulty_data - 0.5)

                            ### INJECT FAULT ###
                            faulty_data_int, sign_bit, original_bit_value = inject_SEU(
                                faulty_data, bit_idx, num_bits
                            )
                            upto_output[0][0][neuron_idx] = faulty_data_int * scale_factors[layer_idx - 1]
                        
                        # Convert output to PyTorch tensor for next stage
                        upto_output_tensor = torch.tensor(upto_output[0])

                        ### Execute inference from current layer onwards ###
                        from_output = run_inference(ort_from_session, upto_output_tensor)
                        faulty_prediction = np.argmax(from_output[0][0])

                        ### RESET FAULT (restore original value) ###
                        if len(activation_layer_shapes[layer_idx]) > 2:
                            upto_output[0][0][channel][row][col] = faulty_data * scale_factors[layer_idx - 1]
                        else:
                            upto_output[0][0][neuron_idx] = faulty_data * scale_factors[layer_idx - 1]

                        # Track total injected faults statistics
                        total_faults_injected += 1
                        faults_per_layer[layer_idx] += 1
                        faults_per_bit_position[num_bits - 1 - bit_idx] += 1

                        # Track errors (misclassifications)
                        if faulty_prediction != golden_prediction:
                            total_errors_detected += 1
                            errors_per_layer[layer_idx] += 1
                            errors_per_bit_position[num_bits - 1 - bit_idx] += 1

                            # Categorize errors by sign and bit flip direction
                            if sign_bit == '0' and original_bit_value == '0': 
                                errors_positive_0to1[bit_idx][layer_idx] += 1 
                            elif sign_bit == '0' and original_bit_value == '1':
                                errors_positive_1to0[bit_idx][layer_idx] += 1  
                            elif sign_bit == '1' and original_bit_value == '0': 
                                errors_negative_0to1[bit_idx][layer_idx] += 1  
                            else:
                                errors_negative_1to0[bit_idx][layer_idx] += 1  

                        # Update progress bar
                        pbar.update(1)

                file_counter += 1  # Move to next fault index file (layer + bit position)

        file_counter = 0  # Reset counter for next image

injection_end_time = time.time()
execution_time = injection_end_time - injection_start_time

# Calculate accuracy on test dataset
num_correct = 0
num_total = 0

# Iterate through test dataset
for images, labels in tqdm(testloader, desc="Calculating accuracy"):
    for i in range(images.size(0)):
        image = images[i]
        label = labels[i].item()
        
        # Adjust labels for 'letters' variant (apply -1 offset)
        if variant == 'letters':
            label -= 1
            
        output = run_inference(ort_ref_session, image)
        predicted_class = np.argmax(output[0], axis=1)
        num_total += 1
        if predicted_class == label:
            num_correct += 1

# Calculate final accuracy
accuracy = num_correct / num_total

# Generate report file
report_path = (f'results/{variant}/{num_bits}bits_results/'
               f'{num_bits}bits_{model_name}_{dataset_name}_{variant}_'
               f'SFI4D_{num_images}imgs_report.txt')

with open(report_path, 'w') as report_file:
    separator = "=" * 85
    print(f"Model: {model_name} on {dataset_name} (variant: {variant})\n"
          f"Reference accuracy: {accuracy*100:.2f}%\n\n"
          f"Statistical Fault Injection Results (Activations/Data - SFI4D):\n"
          f"{num_images} images tested. Total execution time: {execution_time:.2f} seconds.\n\n"
          f"{separator}\n"
          f"COPY THE FOLLOWING LINES TO 'SFI4NN_6_Results' NOTEBOOK\n"
          f"{separator}\n\n"
          f"# Total errors detected / faults injected:\n"
          f"total_errors_detected_D = {total_errors_detected}\n"
          f"total_faults_injected_D = {total_faults_injected}\n\n"
          f"# Errors per layer:\n"
          f"errors_per_layer_D = {errors_per_layer}\n"
          f"faults_per_layer_D = {faults_per_layer}\n\n"
          f"# Errors per bit position:\n"
          f"errors_per_bit_position_D = {errors_per_bit_position}\n"
          f"faults_per_bit_position_D = {faults_per_bit_position}\n\n"
          f"# Errors masked by VANDOR:\n"
          f"errors_positive_0to1_D = {errors_positive_0to1}\n"
          f"errors_negative_1to0_D = {errors_negative_1to0}\n\n"
          f"# Errors NOT masked by VANDOR:\n"
          f"errors_positive_1to0_D = {errors_positive_1to0}\n"
          f"errors_negative_0to1_D = {errors_negative_0to1}",
          file=report_file, sep='')


print("SFI4NN_RESULT", {"tool": "SFI4NN", "target": "activations", "net": model_name, "images": num_images,
      "upsets": total_faults_injected, "errors": total_errors_detected, "seconds": execution_time,
      "ms_per_upset": 1000 * execution_time / total_faults_injected})
