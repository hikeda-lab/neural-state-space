"""
State Transition Operator for Neural State-Space Models.

The state transition operator 𝒜ψ updates the latent state:
ψ_{t+1} = 𝒜ψ(ψ_t)

Can be linear (Koopman-style) or nonlinear (MLP).
"""

import torch
import torch.nn as nn
from typing import List, Optional

from .encoder import get_activation


class StateTransition(nn.Module):
    """
    State transition operator 𝒜ψ for latent dynamics.

    ψ_{t+1} = 𝒜ψ(ψ_t)

    Can be:
    - Linear: ψ_{t+1} = A @ ψ_t (Koopman-style)
    - Nonlinear: ψ_{t+1} = MLP(ψ_t)

    Args:
        latent_dim: Dimension of latent state ψ
        hidden_dims: List of hidden layer dimensions (None for linear)
        activation: Activation function name
        linear: If True, use linear state transition
        stable: If True, enforce stability constraint on linear operator
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dims: Optional[List[int]] = None,
        activation: str = "elu",
        linear: bool = False,
        stable: bool = False,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.linear = linear
        self.stable = stable

        if linear:
            # Linear state transition: A matrix
            self.A = nn.Parameter(torch.eye(latent_dim))
            if stable:
                # Initialize with small values for stability
                nn.init.normal_(self.A, mean=0, std=0.1)
            self.network = None
        else:
            # Nonlinear state transition: MLP
            if hidden_dims is None:
                hidden_dims = [256, 256, 256, 256, 256]

            layers = []
            prev_dim = latent_dim

            for hidden_dim in hidden_dims:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                layers.append(get_activation(activation))
                prev_dim = hidden_dim

            # Output layer back to latent dimension
            layers.append(nn.Linear(prev_dim, latent_dim))

            self.network = nn.Sequential(*layers)
            self.n_layers = len(hidden_dims) + 1

    def forward(self, psi: torch.Tensor) -> torch.Tensor:
        """
        Apply state transition.

        Args:
            psi: Current latent state (batch, latent_dim)

        Returns:
            Next latent state ψ_{t+1} (batch, latent_dim)
        """
        if self.linear:
            if self.stable:
                # Enforce stability via spectral normalization
                # Scale A to have spectral radius < 1
                A = self._get_stable_A()
                return torch.matmul(psi, A.T)
            else:
                return torch.matmul(psi, self.A.T)
        else:
            return self.network(psi)

    def _get_stable_A(self) -> torch.Tensor:
        """Get stable A matrix with spectral radius < 1."""
        # Use tanh to bound singular values
        U, S, Vh = torch.linalg.svd(self.A)
        S_stable = torch.tanh(S)  # Bound to (-1, 1)
        return U @ torch.diag(S_stable) @ Vh

    def get_jacobian(self, psi: torch.Tensor) -> torch.Tensor:
        """
        Compute Jacobian ∂ψ_{t+1}/∂ψ_t for EKF.

        Args:
            psi: Current latent state (batch, latent_dim)

        Returns:
            Jacobian matrix (batch, latent_dim, latent_dim)
        """
        if self.linear:
            if self.stable:
                A = self._get_stable_A()
            else:
                A = self.A
            # Jacobian is just A for linear case
            batch_size = psi.shape[0]
            return A.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            # Compute Jacobian via autograd
            batch_size = psi.shape[0]
            psi_expanded = psi.unsqueeze(1).expand(-1, self.latent_dim, -1)
            psi_expanded = psi_expanded.clone().requires_grad_(True)

            # Compute output for each input
            jacobians = []
            for i in range(batch_size):
                psi_i = psi[i:i+1].requires_grad_(True)
                out = self.forward(psi_i)
                jac = torch.autograd.functional.jacobian(
                    lambda x: self.forward(x).squeeze(0),
                    psi_i.squeeze(0)
                )
                jacobians.append(jac)

            return torch.stack(jacobians)


class ResidualStateTransition(nn.Module):
    """
    Residual state transition: ψ_{t+1} = ψ_t + MLP(ψ_t)

    Useful for learning dynamics close to identity.

    Args:
        latent_dim: Dimension of latent state ψ
        hidden_dims: List of hidden layer dimensions
        activation: Activation function name
        scale: Scaling factor for residual
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dims: Optional[List[int]] = None,
        activation: str = "elu",
        scale: float = 0.1,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.scale = scale

        if hidden_dims is None:
            hidden_dims = [256, 256, 256]

        layers = []
        prev_dim = latent_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(get_activation(activation))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, latent_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, psi: torch.Tensor) -> torch.Tensor:
        """
        Apply residual state transition.

        Args:
            psi: Current latent state (batch, latent_dim)

        Returns:
            Next latent state ψ_{t+1} (batch, latent_dim)
        """
        return psi + self.scale * self.network(psi)


class InputDependentStateTransition(nn.Module):
    """
    State transition with input dependency: ψ_{t+1} = 𝒜(ψ_t, u_t)

    Used when control input affects latent dynamics.

    Args:
        latent_dim: Dimension of latent state ψ
        input_dim: Dimension of control input u
        hidden_dims: List of hidden layer dimensions
        activation: Activation function name
    """

    def __init__(
        self,
        latent_dim: int,
        input_dim: int,
        hidden_dims: Optional[List[int]] = None,
        activation: str = "elu",
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.input_dim = input_dim

        if hidden_dims is None:
            hidden_dims = [256, 256, 256, 256]

        layers = []
        prev_dim = latent_dim + input_dim  # Concatenate psi and u

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(get_activation(activation))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, latent_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, psi: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """
        Apply input-dependent state transition.

        Args:
            psi: Current latent state (batch, latent_dim)
            u: Control input (batch, input_dim)

        Returns:
            Next latent state ψ_{t+1} (batch, latent_dim)
        """
        combined = torch.cat([psi, u], dim=-1)
        return self.network(combined)
