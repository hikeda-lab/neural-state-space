"""
Decoder networks for Neural State-Space Models.

Decoders 𝒟x and 𝒟y transform latent state ψ to state and output predictions.
- x̃_{t+1} = 𝒟x(ψ_{t+1})
- ỹ_{t+1} = 𝒟y(ψ_{t+1})
"""

import torch
import torch.nn as nn
from typing import List, Optional

from .encoder import get_activation


class Decoder(nn.Module):
    """
    Base decoder network.

    Args:
        latent_dim: Dimension of latent state ψ
        output_dim: Dimension of decoder output
        hidden_dims: List of hidden layer dimensions
        activation: Activation function name
        dropout: Dropout probability
    """

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        hidden_dims: Optional[List[int]] = None,
        activation: str = "elu",
        dropout: float = 0.0,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.output_dim = output_dim

        if hidden_dims is None:
            hidden_dims = [32, 32, 64, 64, 128, 128, 256]

        # Build decoder layers
        layers = []
        prev_dim = latent_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(get_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)
        self.n_layers = len(hidden_dims) + 1

    def forward(self, psi: torch.Tensor) -> torch.Tensor:
        """
        Decode latent state.

        Args:
            psi: Latent state (batch, latent_dim)

        Returns:
            Decoded output (batch, output_dim)
        """
        return self.network(psi)


class StateDecoder(nn.Module):
    """
    State decoder 𝒟x for Case II NSSM.

    x̃_{t+1} = 𝒟x(ψ_{t+1})

    Args:
        latent_dim: Dimension of latent state ψ
        state_dim: Dimension of system state x
        hidden_dims: List of hidden layer dimensions
        activation: Activation function name
    """

    def __init__(
        self,
        latent_dim: int,
        state_dim: int,
        hidden_dims: Optional[List[int]] = None,
        activation: str = "elu",
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.state_dim = state_dim

        if hidden_dims is None:
            hidden_dims = [128, 32, 64, 128, 256]

        self.decoder = Decoder(
            latent_dim=latent_dim,
            output_dim=state_dim,
            hidden_dims=hidden_dims,
            activation=activation,
        )

    def forward(self, psi: torch.Tensor) -> torch.Tensor:
        """
        Decode latent state to system state.

        Args:
            psi: Latent state (batch, latent_dim)

        Returns:
            Predicted state x̃ (batch, state_dim)
        """
        return self.decoder(psi)


class OutputDecoder(nn.Module):
    """
    Output decoder 𝒟y for NSSM.

    ỹ_{t+1} = 𝒟y(ψ_{t+1})

    For curl-free constraints, this outputs a scalar potential whose
    gradient gives the output vector field.

    Args:
        latent_dim: Dimension of latent state ψ
        output_dim: Dimension of system output y
        hidden_dims: List of hidden layer dimensions
        activation: Activation function name
        scalar_output: If True, output scalar potential for curl-free constraint
    """

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        hidden_dims: Optional[List[int]] = None,
        activation: str = "elu",
        scalar_output: bool = False,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.scalar_output = scalar_output

        if hidden_dims is None:
            hidden_dims = [32, 32, 64, 64, 128, 128, 256]

        # For curl-free constraint, output is scalar potential
        actual_output_dim = 1 if scalar_output else output_dim

        self.decoder = Decoder(
            latent_dim=latent_dim,
            output_dim=actual_output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
        )

    def forward(self, psi: torch.Tensor) -> torch.Tensor:
        """
        Decode latent state to system output.

        Args:
            psi: Latent state (batch, latent_dim)

        Returns:
            Predicted output ỹ (batch, output_dim) or scalar potential (batch, 1)
        """
        return self.decoder(psi)


class KoopmanDecoder(nn.Module):
    """
    Koopman-style decoder that mirrors the encoder structure.

    Used for autoencoder-based approaches where the lifting (encoder)
    and de-lifting (decoder) should be consistent.

    Args:
        latent_dim: Dimension of latent state ψ
        state_dim: Dimension of system state x
        output_dim: Dimension of system output y
        encoder_hidden_dims: Hidden dims of encoder (will be reversed)
        activation: Activation function name
    """

    def __init__(
        self,
        latent_dim: int,
        state_dim: int,
        output_dim: int,
        encoder_hidden_dims: Optional[List[int]] = None,
        activation: str = "elu",
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.state_dim = state_dim
        self.output_dim = output_dim

        if encoder_hidden_dims is None:
            encoder_hidden_dims = [256, 128, 128, 64, 64, 32, 32]

        # Reverse encoder structure for decoder
        decoder_hidden_dims = list(reversed(encoder_hidden_dims))

        self.state_decoder = StateDecoder(
            latent_dim=latent_dim,
            state_dim=state_dim,
            hidden_dims=decoder_hidden_dims,
            activation=activation,
        )

        self.output_decoder = OutputDecoder(
            latent_dim=latent_dim,
            output_dim=output_dim,
            hidden_dims=decoder_hidden_dims,
            activation=activation,
        )

    def forward(self, psi: torch.Tensor) -> tuple:
        """
        Decode latent state to state and output.

        Args:
            psi: Latent state (batch, latent_dim)

        Returns:
            Tuple of (x̃, ỹ) predicted state and output
        """
        x_tilde = self.state_decoder(psi)
        y_tilde = self.output_decoder(psi)
        return x_tilde, y_tilde
