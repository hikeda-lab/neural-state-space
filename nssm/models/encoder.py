"""
Encoder network for Neural State-Space Models.

The encoder ℰ transforms inputs to a latent state ψ.
- Case I (I/O data): ψ_t = ℰ(U_{t-H:t}, Y_{t-H:t})
- Case II (State data): ψ_t = ℰ(x_t, u_t)
"""

import torch
import torch.nn as nn
from typing import List, Optional


class Swish(nn.Module):
    """
    Swish activation function: σ(z) = z / (1 + exp(-βz))

    Swish is smooth, non-monotonic, and unbounded from above.
    Important for curl-free constraints as it has smooth higher-order derivatives.
    """

    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.beta * x)


def get_activation(name: str) -> nn.Module:
    """Get activation function by name."""
    activations = {
        "relu": nn.ReLU(),
        "elu": nn.ELU(),
        "leaky_relu": nn.LeakyReLU(),
        "tanh": nn.Tanh(),
        "swish": Swish(),
        "silu": nn.SiLU(),  # PyTorch's built-in Swish
        "gelu": nn.GELU(),
    }
    if name.lower() not in activations:
        raise ValueError(f"Unknown activation: {name}. Choose from {list(activations.keys())}")
    return activations[name.lower()]


class Encoder(nn.Module):
    """
    Encoder network ℰ that transforms inputs to latent state ψ.

    Args:
        input_dim: Dimension of input (concatenated x, u or history U, Y)
        latent_dim: Dimension of latent state ψ
        hidden_dims: List of hidden layer dimensions
        activation: Activation function name
        dropout: Dropout probability (0 for no dropout)
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: Optional[List[int]] = None,
        activation: str = "elu",
        dropout: float = 0.0,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        if hidden_dims is None:
            hidden_dims = [256, 128, 128, 64, 64, 32, 32]

        # Build encoder layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(get_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # Output layer to latent dimension
        layers.append(nn.Linear(prev_dim, latent_dim))

        self.network = nn.Sequential(*layers)

        # Store layer info for ANIL (partial fine-tuning)
        self.n_layers = len(hidden_dims) + 1  # hidden layers + output layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through encoder.

        Args:
            x: Input tensor of shape (batch, input_dim) or (batch, seq_len, input_dim)

        Returns:
            Latent state ψ of shape (batch, latent_dim) or (batch, seq_len, latent_dim)
        """
        return self.network(x)

    def get_layer_params(self, layer_indices: List[int]) -> List[nn.Parameter]:
        """Get parameters for specific layers (for ANIL partial fine-tuning)."""
        params = []
        layer_idx = 0
        for module in self.network:
            if isinstance(module, nn.Linear):
                if layer_idx in layer_indices:
                    params.extend(module.parameters())
                layer_idx += 1
        return params


class HistoryEncoder(nn.Module):
    """
    Encoder for Case I: encodes history of inputs and outputs.

    ψ_t = ℰ(U_{t-H:t}, Y_{t-H:t})

    Args:
        input_dim: Dimension of control input u
        output_dim: Dimension of system output y
        history_len: Window length H of past data
        latent_dim: Dimension of latent state ψ
        hidden_dims: List of hidden layer dimensions
        activation: Activation function name
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        history_len: int,
        latent_dim: int,
        hidden_dims: Optional[List[int]] = None,
        activation: str = "elu",
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.history_len = history_len
        self.latent_dim = latent_dim

        # Total input dimension: history of (u, y) pairs
        total_input_dim = history_len * (input_dim + output_dim)

        self.encoder = Encoder(
            input_dim=total_input_dim,
            latent_dim=latent_dim,
            hidden_dims=hidden_dims,
            activation=activation,
        )

    def forward(
        self,
        u_history: torch.Tensor,
        y_history: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode history of inputs and outputs.

        Args:
            u_history: Input history (batch, history_len, input_dim)
            y_history: Output history (batch, history_len, output_dim)

        Returns:
            Latent state ψ (batch, latent_dim)
        """
        batch_size = u_history.shape[0]

        # Flatten history: (batch, history_len * (input_dim + output_dim))
        u_flat = u_history.reshape(batch_size, -1)
        y_flat = y_history.reshape(batch_size, -1)

        # Concatenate u and y histories
        combined = torch.cat([u_flat, y_flat], dim=-1)

        return self.encoder(combined)


class StateEncoder(nn.Module):
    """
    Encoder for Case II: encodes current state and input.

    ψ_t = ℰ(x_t, u_t)

    Args:
        state_dim: Dimension of system state x
        input_dim: Dimension of control input u
        latent_dim: Dimension of latent state ψ
        hidden_dims: List of hidden layer dimensions
        activation: Activation function name
    """

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        latent_dim: int,
        hidden_dims: Optional[List[int]] = None,
        activation: str = "elu",
    ):
        super().__init__()

        self.state_dim = state_dim
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Total input dimension: state + input
        total_input_dim = state_dim + input_dim

        self.encoder = Encoder(
            input_dim=total_input_dim,
            latent_dim=latent_dim,
            hidden_dims=hidden_dims,
            activation=activation,
        )

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """
        Encode current state and input.

        Args:
            x: State tensor (batch, state_dim)
            u: Input tensor (batch, input_dim)

        Returns:
            Latent state ψ (batch, latent_dim)
        """
        combined = torch.cat([x, u], dim=-1)
        return self.encoder(combined)
