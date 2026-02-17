"""
Physical Constraint Layers for Neural State-Space Models.

Implements constraint operator 𝒫 for:
1. Polytopic constraints: x̂ ∈ {x : Gx ≤ 0}
2. Curl-free (irrotational) vector field constraints: ∇ × h = 0
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class PolytopicConstraint(nn.Module):
    """
    Polytopic constraint layer using ray-based representation.

    Enforces x̂ ∈ G = {x : Gx ≤ 0} using Minkowski-Weyl theorem.

    The constraint is enforced as:
        𝒫x = ℛμ, where μ = ReLU(FC(𝒟x(ψ)))

    where ℛ ∈ R^{n_x × r} is the ray matrix and μ ≥ 0.

    Args:
        state_dim: Dimension of state x
        ray_matrix: Ray matrix ℛ of shape (state_dim, num_rays)
        hidden_dim: Hidden dimension for FC layer
    """

    def __init__(
        self,
        state_dim: int,
        ray_matrix: torch.Tensor,
        hidden_dim: Optional[int] = None,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.num_rays = ray_matrix.shape[1]

        # Register ray matrix as buffer (not trainable)
        self.register_buffer("ray_matrix", ray_matrix)

        if hidden_dim is None:
            hidden_dim = self.num_rays

        # FC layer to map decoder output to ray coefficients
        self.fc = nn.Linear(state_dim, self.num_rays)

    def forward(self, x_tilde: torch.Tensor) -> torch.Tensor:
        """
        Apply polytopic constraint.

        Args:
            x_tilde: Unconstrained state prediction (batch, state_dim)

        Returns:
            Constrained state x̂ (batch, state_dim)
        """
        # Compute non-negative ray coefficients
        mu = torch.relu(self.fc(x_tilde))  # (batch, num_rays)

        # Constrained state is conic combination of rays
        x_hat = torch.matmul(mu, self.ray_matrix.T)  # (batch, state_dim)

        return x_hat

    @staticmethod
    def from_inequality(G: torch.Tensor) -> "PolytopicConstraint":
        """
        Create PolytopicConstraint from inequality matrix G.

        Converts {x : Gx ≤ 0} to ray representation using vertex enumeration.

        Args:
            G: Inequality matrix (num_constraints, state_dim)

        Returns:
            PolytopicConstraint instance
        """
        # For simple cases, we can compute rays analytically
        # For general case, use vertex enumeration (scipy or cdd)
        # This is a simplified implementation for common cases

        state_dim = G.shape[1]

        # For a cone defined by Gx ≤ 0, rays are the extreme rays
        # Simplified: use columns of -G^T as approximate rays
        ray_matrix = -G.T

        return PolytopicConstraint(state_dim, ray_matrix)


class PressureGradientConstraint(PolytopicConstraint):
    """
    Pressure gradient constraint for vapor compression systems.

    Ensures non-increasing pressure in direction of refrigerant flow.
    P[i] ≥ P[i+1] for consecutive volume cells.

    Args:
        num_cells: Number of finite volume cells
    """

    def __init__(self, num_cells: int, hidden_dim: Optional[int] = None):
        # Construct ray matrix for pressure ordering
        # Rays represent valid pressure configurations
        state_dim = num_cells

        # Simple ray matrix: rays that maintain pressure ordering
        ray_matrix = self._construct_pressure_rays(num_cells)

        super().__init__(state_dim, ray_matrix, hidden_dim)

    def _construct_pressure_rays(self, n: int) -> torch.Tensor:
        """Construct rays for non-increasing pressure constraint."""
        # Rays: [1, 0, ..., 0], [1, 1, 0, ..., 0], ..., [1, 1, ..., 1]
        rays = torch.zeros(n, n)
        for i in range(n):
            rays[:i+1, i] = 1.0
        return rays


class CurlFreeConstraint(nn.Module):
    """
    Curl-free vector field constraint.

    Enforces ∇ × h = 0 by modeling h as gradient of scalar potential:
        h = ∇φ

    where φ is learned by the output decoder 𝒟y.

    By Theorem 2 (Helmholtz decomposition):
    A curl-free vector field h = ∇φ for some scalar potential φ.

    Args:
        position_indices: Indices of position components in state vector
            e.g., [0, 1] for 2D position (p_X, p_Y)
        output_dim: Dimension of vector field output
    """

    def __init__(
        self,
        position_indices: Tuple[int, ...],
        output_dim: Optional[int] = None,
    ):
        super().__init__()

        self.position_indices = position_indices
        self.spatial_dim = len(position_indices)

        if output_dim is None:
            output_dim = self.spatial_dim

        self.output_dim = output_dim

    def forward(
        self,
        scalar_potential: torch.Tensor,
        state: torch.Tensor,
        create_graph: bool = True,
    ) -> torch.Tensor:
        """
        Compute curl-free vector field as gradient of scalar potential.

        Args:
            scalar_potential: Scalar potential φ (batch, 1)
            state: State vector containing position (batch, state_dim)
            create_graph: Whether to create graph for higher-order derivatives

        Returns:
            Curl-free vector field h = ∇φ (batch, spatial_dim)
        """
        # Extract position from state
        position = state[:, self.position_indices]

        # Ensure position requires grad for autograd
        if not position.requires_grad:
            position = position.requires_grad_(True)

        # Compute gradient of scalar potential w.r.t. position
        # h = ∇_p φ
        grad_outputs = torch.ones_like(scalar_potential)

        gradient = torch.autograd.grad(
            outputs=scalar_potential,
            inputs=position,
            grad_outputs=grad_outputs,
            create_graph=create_graph,
            retain_graph=True,
            allow_unused=False,
        )[0]

        return gradient

    def compute_with_encoder_decoder(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        state: torch.Tensor,
        input: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute curl-free output through full encoder-decoder path.

        h(x, u) = ∇ 𝒟y ∘ ℰ(x, u)

        This ensures proper gradient flow for training.

        Args:
            encoder: Encoder network ℰ
            decoder: Output decoder 𝒟y (outputs scalar potential)
            state: State vector (batch, state_dim)
            input: Control input (batch, input_dim)

        Returns:
            Curl-free vector field (batch, spatial_dim)
        """
        # Make state differentiable w.r.t. position components
        state = state.clone().requires_grad_(True)

        # Forward pass through encoder and decoder
        latent = encoder(state, input)
        scalar_potential = decoder(latent)

        # Compute gradient w.r.t. position
        return self.forward(scalar_potential, state)


class IdentityConstraint(nn.Module):
    """
    Identity constraint (no constraint).

    Used when no physical constraints need to be enforced.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pass through unchanged."""
        return x


class CompositeConstraint(nn.Module):
    """
    Composite constraint combining multiple constraints.

    Args:
        state_constraint: Constraint for state 𝒫x
        output_constraint: Constraint for output 𝒫y
    """

    def __init__(
        self,
        state_constraint: Optional[nn.Module] = None,
        output_constraint: Optional[nn.Module] = None,
    ):
        super().__init__()

        self.state_constraint = state_constraint or IdentityConstraint()
        self.output_constraint = output_constraint or IdentityConstraint()

    def forward(
        self,
        x_tilde: torch.Tensor,
        y_tilde: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply constraints to state and output.

        Args:
            x_tilde: Unconstrained state prediction
            y_tilde: Unconstrained output prediction (or scalar potential)
            state: Current state (needed for curl-free constraint)

        Returns:
            Tuple of constrained (x̂, ŷ)
        """
        x_hat = self.state_constraint(x_tilde)

        if isinstance(self.output_constraint, CurlFreeConstraint) and state is not None:
            y_hat = self.output_constraint(y_tilde, state)
        else:
            y_hat = self.output_constraint(y_tilde)

        return x_hat, y_hat
