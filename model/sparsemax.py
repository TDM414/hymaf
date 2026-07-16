import torch
import torch.nn as nn
import numpy as np

class Sparsemax(nn.Module):
    """
    An implementation of Sparsemax activation function.
    Based on Martins & Astudillo 2016: "From Softmax to Sparsemax: A Sparse Model of Attention and Multi-Label Classification".
    Supports both batched and unbatched inputs.
    """
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, input):
        # input shape: (batch_size, num_features) or (num_features,)
        original_shape = input.shape
        if len(original_shape) == 1:
            input = input.unsqueeze(0)
            
        dim = self.dim
        if dim < 0:
            dim = len(input.shape) + dim
            
        number_of_features = input.size(dim)
        
        # Sort input in descending order
        input_sorted, _ = torch.sort(input, dim=dim, descending=True)
        
        # Calculate cumulative sum
        input_cumsum = torch.cumsum(input_sorted, dim=dim)
        
        # Find k(z)
        k_indices = torch.arange(1, number_of_features + 1, device=input.device, dtype=input.dtype)
        if len(original_shape) > 1:
            k_indices = k_indices.repeat(input.size(0), 1)
            
        support = 1 + k_indices * input_sorted > input_cumsum
        
        # Find max support index where support is True
        support_indices = k_indices * support.long()
        k_z, _ = torch.max(support_indices, dim=dim, keepdim=True)
        
        # Gather sum up to k_z (k_z is 1-indexed, so we subtract 1 for 0-indexed gather)
        sum_k_z = torch.gather(input_cumsum, dim=dim, index=k_z - 1)
        
        # Calculate tau(z)
        tau_z = (sum_k_z - 1.0) / k_z.to(dtype=input.dtype)
        
        # Return max(0, input - tau_z)
        output = torch.clamp(input - tau_z, min=0.0)
        
        if len(original_shape) == 1:
            output = output.squeeze(0)
        return output

def sparsemax_numpy(x):
    """
    Fast NumPy implementation of Sparsemax for unbatched 1D arrays during inference/backtesting.
    """
    if len(x.shape) > 1:
        # If multi-dimensional, flatten or apply along last axis
        # For our backtesting, we only use unbatched 1D arrays
        raise ValueError("sparsemax_numpy is designed for 1D arrays only.")
        
    sorted_x = np.sort(x)[::-1]
    cumsum_x = np.cumsum(sorted_x)
    k_indices = np.arange(1, len(x) + 1)
    support = 1 + k_indices * sorted_x > cumsum_x
    k_z = np.max(k_indices[support])
    tau_z = (cumsum_x[k_z - 1] - 1.0) / k_z
    return np.clip(x - tau_z, 0.0, None)
