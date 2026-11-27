# PyTorch core libraries for neural network operations
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from torch.utils.data import DataLoader
from torchvision import datasets

# Brevitas library for Quantization-Aware Training
import brevitas
import brevitas.nn as qnn

from brevitas.quant import Int8WeightPerTensorFixedPoint
from brevitas.quant import Int8ActPerTensorFloat
from brevitas.quant.scaled_int import Int8Bias
from brevitas.quant import Int8Bias
from brevitas.nn import QuantLinear
from brevitas.export import export_qonnx
from brevitas.export import export_onnx_qcdq

# ONNX related libraries for model export and optimization
import onnx
import onnxruntime as ort
import onnxoptimizer

# Standard libraries
import os
import numpy as np
from tqdm import tqdm
# Use GPU if available, otherwise fall back to CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Limit CPU threads
torch.set_num_threads(1)


# Quantization configuration

nb_bits = 8  # Number of bits for quantization (8-bit quantization)

# Model and dataset configuration

model_name = 'LeNet' # Model architecture name
dataset_name = 'EMNIST' # Dataset name
variant = 'digits'  # EMNIST variant: 'digits', 'letters', 'balanced', etc.
out_classes = 10  # Number of output classes (10 for digits, 26 for letters, 47 or 62 for other variants)

# Training hyperparameters

batch_size = 64 # Batch size for training and testing
learning_rate = 0.001 # Learning rate for the optimizer
num_epochs = 1 # Number of training epochs
weight_decay = 1e-4  # L2 regularization factor (adjustable between 1e-4 and 5e-4)
momentum = 0.9 # Momentum for SGD optimizer
# EMNIST uses the same normalization parameters as MNIST
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  # Mean and standard deviation for EMNIST
])

# Load EMNIST dataset with specified variant
train_dataset = torchvision.datasets.MNIST(root='/speed-scratch/n_trinh2/Framework_thesis/data', train=True, download=False, transform=transform)

test_dataset = torchvision.datasets.MNIST(root='/speed-scratch/n_trinh2/Framework_thesis/data', train=False, download=False, transform=transform)

# Create data loaders for training and testing
train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=64, shuffle=False)
class QuantLeNet(nn.Module):
    def __init__(self):
        super(QuantLeNet, self).__init__()

        # Input quantization layer
        self.quant_input = qnn.QuantIdentity(
            bit_width=nb_bits,
            output_bit_width=nb_bits,
            output_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True
        )

        self.conv1 = qnn.QuantConv2d(
            1, 6, kernel_size=5, stride=1, padding=2,
            # Weight quantization
            weight_quant=Int8WeightPerTensorFixedPoint,
            weight_bit_width=nb_bits,
            # Bias quantization (disabled for this model)
            bias=False,
            bias_quant=Int8Bias,
            # Output quantization
            output_bit_width=nb_bits,
            output_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True
        )

        self.relu1 = qnn.QuantReLU(
            bit_width=nb_bits,
            output_bit_width=nb_bits,
            output_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True
        )
        
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.conv2 = qnn.QuantConv2d(
            6, 16, kernel_size=5, stride=1,
            weight_quant=Int8WeightPerTensorFixedPoint,
            weight_bit_width=nb_bits,
            bias=False,
            bias_quant=Int8Bias,
            output_bit_width=nb_bits,
            output_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True
        )
        
        self.relu2 = qnn.QuantReLU(
            bit_width=nb_bits,
            output_bit_width=nb_bits,
            output_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True
        )
        
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.flatten = nn.Flatten()
        
        self.fc1 = qnn.QuantLinear(
            16 * 5 * 5, 120,
            weight_quant=Int8WeightPerTensorFixedPoint,
            weight_bit_width=nb_bits,
            bias=False,
            bias_quant=Int8Bias,
            output_bit_width=nb_bits,
            output_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True
        )

        self.relu3 = qnn.QuantReLU(
            bit_width=nb_bits,
            output_bit_width=nb_bits,
            output_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True
        )
        
        self.fc2 = qnn.QuantLinear(
            120, 84,
            weight_quant=Int8WeightPerTensorFixedPoint,
            weight_bit_width=nb_bits,
            bias=False,
            bias_quant=Int8Bias,
            output_bit_width=nb_bits,
            output_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True
        )
        
        self.relu4 = qnn.QuantReLU(
            bit_width=nb_bits,
            output_bit_width=nb_bits,
            output_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True
        )
        
        self.fc3 = qnn.QuantLinear(
            84, out_classes,
            weight_quant=Int8WeightPerTensorFixedPoint,
            weight_bit_width=nb_bits,
            bias=False,
            bias_quant=Int8Bias,
            output_bit_width=nb_bits,
            output_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True
        )

    def forward(self, x):
        x = self.quant_input(x) # Layer 0: Input quantization
        x = self.conv1(x)       # Layer 1: First convolution
        x = self.relu1(x)       # Layer 2: First activation
        x = self.pool1(x)       # Layer 3: First pooling
        x = self.conv2(x)       # Layer 4: Second convolution
        x = self.relu2(x)       # Layer 5: Second activation
        x = self.pool2(x)       # Layer 6: Second pooling
        x = self.flatten(x)     # Layer 7: Flatten to 1D
        x = self.fc1(x)         # Layer 8: First fully connected
        x = self.relu3(x)       # Layer 9: Third activation
        x = self.fc2(x)         # Layer 10: Second fully connected
        x = self.relu4(x)       # Layer 11: Fourth activation
        x = self.fc3(x)         # Layer 12: Output layer
        return x
model = QuantLeNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# Training loop
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    # Progress bar for monitoring training
    progress_bar = tqdm(
        enumerate(train_loader), 
        total=len(train_loader), 
        desc=f'Epoch [{epoch+1}/{num_epochs}]', 
        leave=False
    )

    for i, (inputs, labels) in progress_bar:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)

        # Adjust labels for 'letters' variant (EMNIST labels start at 1 for letters)
        if variant == "letters":
            labels = labels - 1
            
        # Compute loss
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item()

        # Update progress bar with current average loss
        progress_bar.set_postfix(loss=running_loss/(i+1))

    scheduler.step()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")
model.eval()

# Initialize tracking variables
correct = 0
total = 0
running_loss = 0.0

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Adjust labels for 'letters' variant
        if variant == "letters":
            labels = labels - 1

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)

        # Count correct predictions
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

average_loss = running_loss / len(test_loader)
accuracy = 100 * correct / total

print(f"Test Loss: {average_loss:.4f}, Test Accuracy: {accuracy:.2f}%")
# Create output directory if it doesn't exist
output_dir = f'results/{variant}/{nb_bits}bits_results'
os.makedirs(output_dir, exist_ok=True)

# Define export paths
qonnx_path = os.path.join(output_dir, f'{nb_bits}bits_{model_name}_{dataset_name}_{variant}_qonnx.onnx')
qcqd_path = os.path.join(output_dir, f'{nb_bits}bits_{model_name}_{dataset_name}_{variant}_qcdq.onnx')
faulty_qcqd_path = os.path.join(output_dir, f'{nb_bits}bits_{model_name}_{dataset_name}_{variant}_faulty_qcdq.onnx')

# Move model to CPU for export
model.to('cpu')

# Export to QONNX format (for FINN framework)
export_qonnx(
    module=model, 
    input_t=torch.randn(1, 1, 28, 28),  # Dummy input for tracing
    export_path=qonnx_path, 
    opset_version=11, 
    disable_warnings=True
)

# Export to QCDQ format (for ONNXRuntime)
exported_model = export_onnx_qcdq(
    model, 
    args=torch.randn(1, 1, 28, 28), 
    export_path=qcqd_path, 
    opset_version=13
)

# Export additional QCDQ model (for fault injection experiments)
exported_model = export_onnx_qcdq(
    model, 
    args=torch.randn(1, 1, 28, 28), 
    export_path=faulty_qcqd_path, 
    opset_version=13
)
def export_model_up_to_layer(model, layer_number, export_path, input_shape=(1, 1, 28, 28), opset_version=13):

    """Export a partial model containing layers from the beginning up to a specified layer.
    
    This function creates and exports a truncated version of the model, useful for
    analyzing intermediate representations, debugging, or conducting layer-wise
    fault injection experiments.
    
    Args:
        model (nn.Module): Full neural network model to be partially exported.
        layer_number (int): Index of the layer to stop before (exclusive). 
            For example, layer_number=5 exports layers 0-4.
        export_path (str): Filesystem path where the ONNX model will be saved.
        input_shape (tuple, optional): Shape of the input tensor including batch 
            dimension. Defaults to (1, 1, 28, 28) for EMNIST.
        opset_version (int, optional): ONNX opset version for compatibility. 
            Defaults to 13.
    
    Returns:
        None
        
    Example:
        >>> export_model_up_to_layer(model, 5, "partial_model.onnx")
        Model exported up to layer 5 at partial_model.onnx
        
    Note:
        The exported model will have a different input/output signature than
        the original model and should be used carefully in inference pipelines.
    """

    # Create partial model with layers 0 to layer_number-1
    partial_model = nn.Sequential(*list(model.children())[:layer_number])
    partial_model.eval()
    dummy_input = torch.randn(*input_shape)
    
    # Export to ONNX
    export_onnx_qcdq(partial_model, args=dummy_input, export_path=export_path, opset_version=opset_version)
    print(f'Model exported up to layer {layer_number} at {export_path}')

def export_model_from_layer(model, layer_number, export_path, input_shape=(1, 1, 28, 28), opset_version=13):

    """Export a partial model containing layers from a specified layer to the end.
    
    This function creates and exports a model starting from an intermediate layer,
    automatically determining the correct input shape based on the previous layer's
    output. Useful for analyzing model behavior from specific points forward or
    for distributed inference scenarios.
    
    Args:
        model (nn.Module): Full neural network model to be partially exported.
        layer_number (int): Index of the first layer to include (inclusive).
            For example, layer_number=5 exports layers 5 onwards.
        export_path (str): Filesystem path where the ONNX model will be saved.
        input_shape (tuple, optional): Shape of the original model's input tensor.
            Used to infer intermediate shapes. Defaults to (1, 1, 28, 28).
        opset_version (int, optional): ONNX opset version for compatibility.
            Defaults to 13.
    
    Returns:
        None
        
    Example:
        >>> export_model_from_layer(model, 5, "model_from_layer5.onnx")
        Model exported from layer 5 at model_from_layer5.onnx
        
    Note:
        This function handles shape transitions (e.g., after Flatten layers)
        automatically by probing the model with a dummy input.
    """
    
    # Get output shapes at each layer to determine correct input shape
    shapes = get_layer_shapes(model, input_shape)
    
    # Determine input shape for the partial model
    if layer_number > 0:
        output_shape_from_previous_layer = shapes[layer_number - 1][2]
    else:
        output_shape_from_previous_layer = input_shape
    
    # Handle shape differences (e.g., after Flatten layer)
    if len(output_shape_from_previous_layer) > 2:
        dummy_input = torch.randn(*output_shape_from_previous_layer)
    else:
        dummy_input = torch.randn(output_shape_from_previous_layer)
    
    # Create partial model starting from specified layer
    partial_model = nn.Sequential(*list(model.children())[layer_number:])
    
    # Export to ONNX
    export_onnx_qcdq(partial_model, args=dummy_input, export_path=export_path, opset_version=opset_version)
    print(f'Model exported from layer {layer_number} at {export_path}')

def get_layer_shapes(model, input_shape):

    """Extract the output shape at each layer of the model through forward propagation.
    
    This function performs a forward pass with a dummy input to determine the
    tensor shapes at each layer's output. Essential for understanding model
    architecture and for creating partial models with correct input dimensions.
    
    Args:
        model (nn.Module): Neural network model to analyze.
        input_shape (tuple): Shape of the input tensor including batch dimension,
            e.g., (1, 1, 28, 28) for a single EMNIST image.
        
    Returns:
        list of tuple: A list where each element is a tuple containing:
            - layer_index (int): Zero-based index of the layer
            - layer_name (str): Class name of the layer (e.g., 'QuantConv2d')
            - output_shape (torch.Size): Shape of the layer's output tensor
            
    Example:
        >>> shapes = get_layer_shapes(model, (1, 1, 28, 28))
        >>> print(shapes[0])
        (0, 'QuantIdentity', torch.Size([1, 1, 28, 28]))
        
    Note:
        This function runs an actual forward pass and may take time for large models.
        The model should be in evaluation mode for consistent results.
    """

    dummy_input = torch.randn(*input_shape)
    x = dummy_input
    shapes = []
    
    # Forward pass through each layer to get output shapes
    for i, layer in enumerate(model.children()):
        x = layer(x)
        shapes.append((i, layer.__class__.__name__, x.shape))
    
    return shapes

def create_directory(path):

    """Create a directory if it doesn't already exist.
    
    Safe wrapper around os.makedirs that checks for directory existence
    before attempting creation, preventing errors from duplicate calls.
    
    Args:
        path (str): Filesystem path of the directory to create. Can be
            relative or absolute, and may include nested directories.
    
    Returns:
        None
        
    Example:
        >>> create_directory("results/experiment_1/models")
        >>> # Creates nested directories if they don't exist
        
    Note:
        This function silently succeeds if the directory already exists.
        Parent directories are created automatically if needed.
    """

    if not os.path.exists(path):
        os.makedirs(path)

# Create directories for storing partial models
create_directory(f'results/{variant}/{nb_bits}bits_results/Models_upTo')
create_directory(f'results/{variant}/{nb_bits}bits_results/Models_from')

# Get and display shapes at each layer
shapes = get_layer_shapes(model, (1, 1, 28, 28))
print(shapes)

# Export all partial models
for i in range(len(shapes)):
    
    # Export model up to layer i
    export_model_up_to_layer(
        model, 
        i, 
        f'results/{variant}/{nb_bits}bits_results/Models_upTo/partial_model_up_to_layer_{i}.onnx'
    )

    # Export model from layer i onwards
    export_model_from_layer(
        model, 
        i, 
        f'results/{variant}/{nb_bits}bits_results/Models_from/partial_model_from_layer_{i}.onnx'
    )
# These factors are crucial for converting between quantized and floating-point values
scales_factor = []

scales_factor.append(model.quant_input.quant_output_scale().item())  # Input quantization scale
scales_factor.append(model.conv1.quant_output_scale().item())        # Conv1 output scale
scales_factor.append(model.relu1.quant_output_scale().item())        # ReLU1 output scale
scales_factor.append(model.relu1.quant_output_scale().item())        # Pool1 (same as ReLU1)
scales_factor.append(model.conv2.quant_output_scale().item())        # Conv2 output scale
scales_factor.append(model.relu2.quant_output_scale().item())        # ReLU2 output scale
scales_factor.append(model.relu2.quant_output_scale().item())        # Pool2 (same as ReLU2)
scales_factor.append(model.relu2.quant_output_scale().item())        # Flatten (same as ReLU2)
scales_factor.append(model.fc1.quant_output_scale().item())          # FC1 output scale
scales_factor.append(model.relu3.quant_output_scale().item())        # ReLU3 output scale
scales_factor.append(model.fc2.quant_output_scale().item())          # FC2 output scale
scales_factor.append(model.relu4.quant_output_scale().item())        # ReLU4 output scale
scales_factor.append(model.fc3.quant_output_scale().item())          # FC3 output scale

# Define path for saving scale factors
scales_path = os.path.join(output_dir, f'{nb_bits}bits_{model_name}_{dataset_name}_{variant}_scales_factor.txt')

# Export scale factors to text file for later use in inference or analysis
with open(scales_path, "w") as file:
    file.write(f"{scales_factor}")
