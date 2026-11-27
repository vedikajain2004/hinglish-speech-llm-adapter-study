"""
Adapter Module

To Extend:
    1. Make a new class subclassing `Adapter` with the following methods:
        - `__init__`: Initialize the adapter
        - `forward`: Forward pass
        - `project`: Project the output of the adapter to the LLM input dimension
"""

from abc import ABC, abstractmethod
from typing import Dict
import inspect

import torch
import torch.nn as nn

ADAPTER_REGISTRY = {}
ADAPTER_CONFIG = dict()


def register_adapter(name):
    """
    Decorator to register adapter classes in the ADAPTER_REGISTRY dictionary.

    Args:
        name (str): The name of the adapter.
    """

    def wrapper(cls):
        ADAPTER_REGISTRY[name] = cls
        return cls

    return wrapper


def get_adapter_class(name):
    """Get adapter class by name from registry"""
    if name not in ADAPTER_REGISTRY:
        available_adapters = list(ADAPTER_REGISTRY.keys())
        raise ValueError(
            f"Unknown adapter class: {name}. Available options: {available_adapters}"
        )
    return ADAPTER_REGISTRY[name]


class Adapter(ABC, nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        # Subclasses can consume what they need from kwargs; extras are ignored.

    @abstractmethod
    def forward(self, x):
        pass

@register_adapter("bottleneck-adapter")
class BottleneckAdapter(Adapter):
    def __init__(self, input_dim, output_dim, hidden_dim=256):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.SiLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        return x

@register_adapter("bottleneck-adapter-large")
class BottleneckAdapterLarge(Adapter):
    def __init__(self, input_dim, output_dim, hidden_dim=512):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.SiLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        return x
    
@register_adapter("mrcnn-adapter-large")
class MultiResolutionConvLargeAdapter(Adapter):
    def __init__(self, input_dim, output_dim, hidden_dim=256):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        # 3 convs at different resolutions
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, kernel_size=3, stride=1, padding=1)
        self.batch_norm1 = nn.BatchNorm1d(hidden_dim)
        self.relu1 = nn.SiLU()
        
        self.conv2 = nn.Conv1d(input_dim, hidden_dim, kernel_size=5, stride=1, padding=2)
        self.batch_norm2 = nn.BatchNorm1d(hidden_dim)
        self.relu2 = nn.SiLU()
        
        self.conv3 = nn.Conv1d(input_dim, hidden_dim, kernel_size=7, stride=1, padding=3)
        self.batch_norm3 = nn.BatchNorm1d(hidden_dim)
        self.relu3 = nn.SiLU()

        # final conv to project back to output_dim
        self.conv_final = nn.Conv1d(hidden_dim * 3, output_dim, kernel_size=1, stride=1, padding=0)
        self.batch_norm_final = nn.BatchNorm1d(output_dim)
        self.relu_final = nn.SiLU()

    def forward(self, x):
        x = x.transpose(1, 2)

        conv1_out = self.conv1(x)
        conv1_out = self.batch_norm1(conv1_out)
        conv1_out = self.relu1(conv1_out)

        conv2_out = self.conv2(x)
        conv2_out = self.batch_norm2(conv2_out)
        conv2_out = self.relu2(conv2_out)

        conv3_out = self.conv3(x)
        conv3_out = self.batch_norm3(conv3_out)
        conv3_out = self.relu3(conv3_out)

        all_conv_out = torch.cat([conv1_out, conv2_out, conv3_out], dim=1)
        x = self.conv_final(all_conv_out)
        x = self.batch_norm_final(x)
        x = self.relu_final(x)

        x = x.transpose(1, 2)
        return x
    
@register_adapter("mrcnn-adapter-small")
class MultiResolutionConvSmallAdapter(Adapter):
    def __init__(self, input_dim, output_dim, hidden_dim=32):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        # 3 convs at different resolutions
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, kernel_size=3, stride=1, padding=1)
        self.batch_norm1 = nn.BatchNorm1d(hidden_dim)
        self.relu1 = nn.SiLU()
        
        self.conv2 = nn.Conv1d(input_dim, hidden_dim, kernel_size=5, stride=1, padding=2)
        self.batch_norm2 = nn.BatchNorm1d(hidden_dim)
        self.relu2 = nn.SiLU()
        
        self.conv3 = nn.Conv1d(input_dim, hidden_dim, kernel_size=7, stride=1, padding=3)
        self.batch_norm3 = nn.BatchNorm1d(hidden_dim)
        self.relu3 = nn.SiLU()

        # final conv to project back to output_dim
        self.conv_final = nn.Conv1d(hidden_dim * 3, output_dim, kernel_size=1, stride=1, padding=0)
        self.batch_norm_final = nn.BatchNorm1d(output_dim)
        self.relu_final = nn.SiLU()

    def forward(self, x):
        x = x.transpose(1, 2)

        conv1_out = self.conv1(x)
        conv1_out = self.batch_norm1(conv1_out)
        conv1_out = self.relu1(conv1_out)

        conv2_out = self.conv2(x)
        conv2_out = self.batch_norm2(conv2_out)
        conv2_out = self.relu2(conv2_out)

        conv3_out = self.conv3(x)
        conv3_out = self.batch_norm3(conv3_out)
        conv3_out = self.relu3(conv3_out)

        all_conv_out = torch.cat([conv1_out, conv2_out, conv3_out], dim=1)
        x = self.conv_final(all_conv_out)
        x = self.batch_norm_final(x)
        x = self.relu_final(x)

        x = x.transpose(1, 2)
        return x