"""
Extended Kalman Filter (EKF) using Neural State-Space Models.

The EKF uses the learned NSSM as the prediction model:
    x_{t+1} = f̂(x_t, u_t) + w_t
    y_t = ĥ(x_t, u_t) + η_t

where f̂ and ĥ are learned by the NSSM, and w_t, η_t are Gaussian noise.

Jacobians F_t = ∂f̂/∂x and H_t = ∂ĥ/∂x are computed via auto-differentiation.
"""

from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import numpy as np


class ExtendedKalmanFilter:
    """
    Extended Kalman Filter using NSSM as prediction model.

    Implements the standard EKF equations:

    Time Update (Prediction):
        P⁻_{k+1} = F_t P⁺_t F_t^T + Q^w_t
        x⁻_{k+1} = f(x⁺_t, u_t)

    Measurement Update (Correction):
        K_t = P⁻_t H_t^T (H_t P⁻_t H_t^T + Q^η_t)^{-1}
        P⁺_t = (I - K_t H_t) P⁻_t
        x⁺_t = x⁻_t + K_t (y_t - h(x⁻_t, u_t))

    Args:
        model: Neural state-space model (NSSM_State)
        state_dim: Dimension of state vector
        output_dim: Dimension of output/measurement
        process_noise_cov: Process noise covariance Q^w (state_dim, state_dim)
        measurement_noise_cov: Measurement noise covariance Q^η (output_dim, output_dim)
        constraint_projection: Optional constraint projection function
        device: Device for computation
    """

    def __init__(
        self,
        model: nn.Module,
        state_dim: int,
        output_dim: int,
        process_noise_cov: Optional[torch.Tensor] = None,
        measurement_noise_cov: Optional[torch.Tensor] = None,
        constraint_projection: Optional[nn.Module] = None,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.model.eval()  # Inference mode

        self.state_dim = state_dim
        self.output_dim = output_dim
        self.device = device

        # Default noise covariances
        if process_noise_cov is None:
            self.Q_w = torch.eye(state_dim, device=device) * 0.01
        else:
            self.Q_w = process_noise_cov.to(device)

        if measurement_noise_cov is None:
            self.Q_eta = torch.eye(output_dim, device=device) * 0.01
        else:
            self.Q_eta = measurement_noise_cov.to(device)

        # Optional constraint projection
        self.constraint_projection = constraint_projection

        # State estimate: (mean, covariance)
        self.x_minus = None  # Prior mean
        self.P_minus = None  # Prior covariance
        self.x_plus = None   # Posterior mean
        self.P_plus = None   # Posterior covariance

    def initialize(
        self,
        x0: torch.Tensor,
        P0: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Initialize filter state.

        Args:
            x0: Initial state estimate (state_dim,) or (1, state_dim)
            P0: Initial covariance (state_dim, state_dim)
        """
        if x0.dim() == 1:
            x0 = x0.unsqueeze(0)

        self.x_minus = x0.to(self.device)
        self.x_plus = x0.to(self.device)

        if P0 is None:
            self.P_minus = torch.eye(self.state_dim, device=self.device)
            self.P_plus = torch.eye(self.state_dim, device=self.device)
        else:
            self.P_minus = P0.to(self.device)
            self.P_plus = P0.to(self.device)

    def predict(
        self,
        u: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Time update (prediction) step.

        P⁻_{k+1} = F_t P⁺_t F_t^T + Q^w_t
        x⁻_{k+1} = f(x⁺_t, u_t)

        Args:
            u: Control input (input_dim,) or (1, input_dim)

        Returns:
            Tuple of (predicted state mean, predicted covariance)
        """
        if u.dim() == 1:
            u = u.unsqueeze(0)
        u = u.to(self.device)

        # Compute predicted state: x⁻_{k+1} = f(x⁺_t, u_t)
        with torch.no_grad():
            # Encode current state
            psi = self.model.encode(self.x_plus, u)
            # Predict next latent state
            psi_next = self.model.state_transition(psi)
            # Decode to state
            x_pred, _ = self.model.decode(psi_next)

        self.x_minus = x_pred

        # Compute Jacobian F_t = ∂f/∂x
        F_t = self._compute_state_jacobian(self.x_plus, u)

        # Update covariance: P⁻_{k+1} = F_t P⁺_t F_t^T + Q^w_t
        self.P_minus = F_t @ self.P_plus @ F_t.T + self.Q_w

        return self.x_minus.squeeze(0), self.P_minus

    def update(
        self,
        y: torch.Tensor,
        u: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Measurement update (correction) step.

        K_t = P⁻_t H_t^T (H_t P⁻_t H_t^T + Q^η_t)^{-1}
        P⁺_t = (I - K_t H_t) P⁻_t
        x⁺_t = x⁻_t + K_t (y_t - h(x⁻_t, u_t))

        Args:
            y: Measurement (output_dim,) or (1, output_dim)
            u: Control input (input_dim,) or (1, input_dim)

        Returns:
            Tuple of (updated state mean, updated covariance)
        """
        if y.dim() == 1:
            y = y.unsqueeze(0)
        if u.dim() == 1:
            u = u.unsqueeze(0)

        y = y.to(self.device)
        u = u.to(self.device)

        # Compute predicted measurement: ŷ = h(x⁻_t, u_t)
        with torch.no_grad():
            psi = self.model.encode(self.x_minus, u)
            _, y_pred = self.model.decode(psi)

        # Compute Jacobian H_t = ∂h/∂x
        H_t = self._compute_output_jacobian(self.x_minus, u)

        # Compute Kalman gain
        # K_t = P⁻_t H_t^T (H_t P⁻_t H_t^T + Q^η_t)^{-1}
        S = H_t @ self.P_minus @ H_t.T + self.Q_eta
        K_t = self.P_minus @ H_t.T @ torch.linalg.inv(S)

        # Update state estimate
        # x⁺_t = x⁻_t + K_t (y_t - h(x⁻_t, u_t))
        innovation = y - y_pred
        self.x_plus = self.x_minus + (K_t @ innovation.T).T

        # Update covariance
        # P⁺_t = (I - K_t H_t) P⁻_t
        I = torch.eye(self.state_dim, device=self.device)
        self.P_plus = (I - K_t @ H_t) @ self.P_minus

        # Apply constraint projection if available
        if self.constraint_projection is not None:
            self.x_plus = self._apply_constraint(self.x_plus, u)

        return self.x_plus.squeeze(0), self.P_plus

    def step(
        self,
        y: torch.Tensor,
        u: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform one complete EKF step (predict + update).

        Args:
            y: Measurement
            u: Control input

        Returns:
            Tuple of (state estimate, covariance)
        """
        self.predict(u)
        return self.update(y, u)

    def _compute_state_jacobian(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute Jacobian F_t = ∂f/∂x via auto-differentiation.

        f is the state transition: x_{t+1} = 𝒫_x ∘ 𝒟_x ∘ 𝒜 ∘ ℰ(x_t, u_t)

        Args:
            x: State (1, state_dim)
            u: Input (1, input_dim)

        Returns:
            Jacobian matrix (state_dim, state_dim)
        """
        x = x.squeeze(0).requires_grad_(True)
        u = u.squeeze(0)

        def f_func(x_in):
            x_in = x_in.unsqueeze(0)
            u_in = u.unsqueeze(0)
            psi = self.model.encode(x_in, u_in)
            psi_next = self.model.state_transition(psi)
            x_next, _ = self.model.decode(psi_next)
            return x_next.squeeze(0)

        # Compute Jacobian
        jacobian = torch.autograd.functional.jacobian(f_func, x)

        return jacobian

    def _compute_output_jacobian(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute Jacobian H_t = ∂h/∂x via auto-differentiation.

        h is the output function: y_t = 𝒟_y ∘ ℰ(x_t, u_t)

        Args:
            x: State (1, state_dim)
            u: Input (1, input_dim)

        Returns:
            Jacobian matrix (output_dim, state_dim)
        """
        x = x.squeeze(0).requires_grad_(True)
        u = u.squeeze(0)

        def h_func(x_in):
            x_in = x_in.unsqueeze(0)
            u_in = u.unsqueeze(0)
            psi = self.model.encode(x_in, u_in)
            _, y = self.model.decode(psi)
            return y.squeeze(0)

        # Compute Jacobian
        jacobian = torch.autograd.functional.jacobian(h_func, x)

        return jacobian

    def _apply_constraint(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply constraint projection to state estimate.

        Uses autoencoder pair (ℰ, 𝒫_x ∘ 𝒟_x) to project onto feasible set.

        Args:
            x: State estimate
            u: Control input

        Returns:
            Constrained state estimate
        """
        with torch.no_grad():
            psi = self.model.encode(x, u)
            x_constrained, _ = self.model.decode(psi, x)
        return x_constrained

    def filter(
        self,
        y_sequence: torch.Tensor,
        u_sequence: torch.Tensor,
        x0: torch.Tensor,
        P0: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Run EKF on a sequence of measurements.

        Args:
            y_sequence: Measurements (T, output_dim)
            u_sequence: Control inputs (T, input_dim)
            x0: Initial state estimate
            P0: Initial covariance

        Returns:
            Dictionary with:
                - 'x_minus': Prior estimates (T, state_dim)
                - 'x_plus': Posterior estimates (T, state_dim)
                - 'P_minus': Prior covariances (T, state_dim, state_dim)
                - 'P_plus': Posterior covariances (T, state_dim, state_dim)
        """
        T = y_sequence.shape[0]

        # Initialize
        self.initialize(x0, P0)

        # Storage
        x_minus_seq = []
        x_plus_seq = []
        P_minus_seq = []
        P_plus_seq = []

        for t in range(T):
            y_t = y_sequence[t]
            u_t = u_sequence[t]

            # Predict
            x_minus, P_minus = self.predict(u_t)
            x_minus_seq.append(x_minus)
            P_minus_seq.append(P_minus)

            # Update
            x_plus, P_plus = self.update(y_t, u_t)
            x_plus_seq.append(x_plus)
            P_plus_seq.append(P_plus)

        return {
            'x_minus': torch.stack(x_minus_seq),
            'x_plus': torch.stack(x_plus_seq),
            'P_minus': torch.stack(P_minus_seq),
            'P_plus': torch.stack(P_plus_seq),
        }

    def get_confidence_interval(
        self,
        sigma: float = 3.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get confidence interval for current state estimate.

        Args:
            sigma: Number of standard deviations

        Returns:
            Tuple of (lower bound, upper bound)
        """
        std = torch.sqrt(torch.diag(self.P_plus))
        lower = self.x_plus.squeeze() - sigma * std
        upper = self.x_plus.squeeze() + sigma * std
        return lower, upper


class ConstrainedEKF(ExtendedKalmanFilter):
    """
    EKF with explicit state constraints.

    Uses the NSSM's constraint layer to project state estimates
    onto the feasible region after each update.
    """

    def __init__(
        self,
        model: nn.Module,
        state_dim: int,
        output_dim: int,
        process_noise_cov: Optional[torch.Tensor] = None,
        measurement_noise_cov: Optional[torch.Tensor] = None,
        device: str = "cpu",
    ):
        # Use model's constraint as projection
        constraint_projection = getattr(model, 'constraint', None)

        super().__init__(
            model=model,
            state_dim=state_dim,
            output_dim=output_dim,
            process_noise_cov=process_noise_cov,
            measurement_noise_cov=measurement_noise_cov,
            constraint_projection=constraint_projection,
            device=device,
        )

    def update(
        self,
        y: torch.Tensor,
        u: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Measurement update with constraint projection.

        Projects state estimate onto feasible region using Eq. (18):
        x⁺_t ← 𝒫_x ∘ 𝒟_x ∘ ℰ(x⁺_t, u_t)
        """
        # Standard update
        x_plus, P_plus = super().update(y, u)

        # Apply constraint projection (Eq. 18)
        if self.constraint_projection is not None:
            self.x_plus = self._apply_constraint(
                self.x_plus.unsqueeze(0) if self.x_plus.dim() == 1 else self.x_plus,
                u.unsqueeze(0) if u.dim() == 1 else u
            )

        return self.x_plus.squeeze(0), self.P_plus
