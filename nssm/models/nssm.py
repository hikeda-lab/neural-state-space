"""
Neural State-Space Models (NSSM).

Implements two variants:
- NSSM_IO: For input-output data {u, y} (Case I)
- NSSM_State: For state-input-output data {x, u, y} (Case II)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union

from .encoder import Encoder, HistoryEncoder, StateEncoder
from .decoder import StateDecoder, OutputDecoder
from .state_transition import StateTransition, InputDependentStateTransition
from .constraints import IdentityConstraint, CompositeConstraint


class NSSM_IO(nn.Module):
    """
    Neural State-Space Model for input-output data (Case I).

    Architecture (Figure 1[B] in paper):
        ψ_t = ℰ(U_{t-H:t}, Y_{t-H:t})
        ψ_{t+1} = 𝒜ψ(ψ_t)
        ỹ_{t+1} = 𝒟y(ψ_{t+1})
        ŷ_{t+1} = 𝒫(ỹ_{t+1})

    Args:
        input_dim: Dimension of control input u
        output_dim: Dimension of system output y
        latent_dim: Dimension of latent state ψ
        history_len: Window length H of past data
        encoder_hidden_dims: Hidden dimensions for encoder
        decoder_hidden_dims: Hidden dimensions for decoder
        transition_hidden_dims: Hidden dimensions for state transition
        activation: Activation function name
        constraint: Output constraint layer (optional)
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        latent_dim: int = 16,
        history_len: int = 20,
        encoder_hidden_dims: Optional[List[int]] = None,
        decoder_hidden_dims: Optional[List[int]] = None,
        transition_hidden_dims: Optional[List[int]] = None,
        activation: str = "elu",
        constraint: Optional[nn.Module] = None,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.latent_dim = latent_dim
        self.history_len = history_len

        # Default architectures from paper
        if encoder_hidden_dims is None:
            encoder_hidden_dims = [256, 128, 128, 64, 64, 32, 32]
        if decoder_hidden_dims is None:
            decoder_hidden_dims = [32, 32, 64, 64, 128, 128, 256]
        if transition_hidden_dims is None:
            transition_hidden_dims = [256, 256, 256, 256, 256]

        # Encoder: ℰ(U_{t-H:t}, Y_{t-H:t}) -> ψ_t
        self.encoder = HistoryEncoder(
            input_dim=input_dim,
            output_dim=output_dim,
            history_len=history_len,
            latent_dim=latent_dim,
            hidden_dims=encoder_hidden_dims,
            activation=activation,
        )

        # State transition: 𝒜ψ(ψ_t) -> ψ_{t+1}
        self.state_transition = StateTransition(
            latent_dim=latent_dim,
            hidden_dims=transition_hidden_dims,
            activation=activation,
        )

        # Output decoder: 𝒟y(ψ) -> ỹ
        self.output_decoder = OutputDecoder(
            latent_dim=latent_dim,
            output_dim=output_dim,
            hidden_dims=decoder_hidden_dims,
            activation=activation,
        )

        # Constraint layer: 𝒫(ỹ) -> ŷ
        self.constraint = constraint or IdentityConstraint()

    def encode(
        self,
        u_history: torch.Tensor,
        y_history: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode history to latent state.

        Args:
            u_history: Input history (batch, history_len, input_dim)
            y_history: Output history (batch, history_len, output_dim)

        Returns:
            Latent state ψ (batch, latent_dim)
        """
        return self.encoder(u_history, y_history)

    def step(self, psi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Single prediction step.

        Args:
            psi: Current latent state (batch, latent_dim)

        Returns:
            Tuple of (next latent state, predicted output)
        """
        psi_next = self.state_transition(psi)
        y_tilde = self.output_decoder(psi_next)
        y_hat = self.constraint(y_tilde)
        return psi_next, y_hat

    def forward(
        self,
        u_history: torch.Tensor,
        y_history: torch.Tensor,
        prediction_horizon: int = 1,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Multi-step prediction.

        Args:
            u_history: Input history (batch, history_len, input_dim)
            y_history: Output history (batch, history_len, output_dim)
            prediction_horizon: Number of steps to predict

        Returns:
            Tuple of (final latent state, list of predicted outputs)
        """
        # Encode history to initial latent state
        psi = self.encode(u_history, y_history)

        # Multi-step prediction
        predictions = []
        for _ in range(prediction_horizon):
            psi, y_hat = self.step(psi)
            predictions.append(y_hat)

        return psi, predictions

    def get_trainable_params(
        self,
        include_encoder: bool = True,
        include_transition: bool = True,
        include_decoder: bool = True,
    ) -> List[nn.Parameter]:
        """Get trainable parameters (for ANIL partial fine-tuning)."""
        params = []
        if include_encoder:
            params.extend(self.encoder.parameters())
        if include_transition:
            params.extend(self.state_transition.parameters())
        if include_decoder:
            params.extend(self.output_decoder.parameters())
        return params


class NSSM_State(nn.Module):
    """
    Neural State-Space Model for state-input-output data (Case II).

    Architecture (Figure 1[C] in paper):
        ψ_t = ℰ(x_t, u_t)
        ψ_{t+1} = 𝒜ψ(ψ_t)
        x̃_{t+1} = 𝒟x(ψ_{t+1})
        ỹ_{t+1} = 𝒟y(ψ_{t+1})
        x̂_{t+1}, ŷ_{t+1} = 𝒫(x̃_{t+1}, ỹ_{t+1})

    Similar to Koopman autoencoder architecture.

    Args:
        state_dim: Dimension of system state x
        input_dim: Dimension of control input u
        output_dim: Dimension of system output y
        latent_dim: Dimension of latent state ψ
        encoder_hidden_dims: Hidden dimensions for encoder
        state_decoder_hidden_dims: Hidden dimensions for state decoder
        output_decoder_hidden_dims: Hidden dimensions for output decoder
        transition_hidden_dims: Hidden dimensions for state transition
        activation: Activation function name
        constraint: Constraint layer (optional)
        use_input_in_transition: Whether to use u in state transition
    """

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        output_dim: int,
        latent_dim: int = 128,
        encoder_hidden_dims: Optional[List[int]] = None,
        state_decoder_hidden_dims: Optional[List[int]] = None,
        output_decoder_hidden_dims: Optional[List[int]] = None,
        transition_hidden_dims: Optional[List[int]] = None,
        activation: str = "elu",
        constraint: Optional[nn.Module] = None,
        use_input_in_transition: bool = False,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.latent_dim = latent_dim
        self.use_input_in_transition = use_input_in_transition

        # Default architectures
        if encoder_hidden_dims is None:
            encoder_hidden_dims = [256, 128, 128, 64, 32, 32]
        if state_decoder_hidden_dims is None:
            state_decoder_hidden_dims = [128, 32, 64, 128, 256]
        if output_decoder_hidden_dims is None:
            output_decoder_hidden_dims = [32, 32, 64, 64, 128, 128, 256]
        if transition_hidden_dims is None:
            transition_hidden_dims = [256, 256, 256, 256, 256, 256]

        # Encoder: ℰ(x_t, u_t) -> ψ_t
        self.encoder = StateEncoder(
            state_dim=state_dim,
            input_dim=input_dim,
            latent_dim=latent_dim,
            hidden_dims=encoder_hidden_dims,
            activation=activation,
        )

        # State transition: 𝒜ψ(ψ_t) -> ψ_{t+1} or 𝒜ψ(ψ_t, u_t) -> ψ_{t+1}
        if use_input_in_transition:
            self.state_transition = InputDependentStateTransition(
                latent_dim=latent_dim,
                input_dim=input_dim,
                hidden_dims=transition_hidden_dims,
                activation=activation,
            )
        else:
            self.state_transition = StateTransition(
                latent_dim=latent_dim,
                hidden_dims=transition_hidden_dims,
                activation=activation,
            )

        # State decoder: 𝒟x(ψ) -> x̃
        self.state_decoder = StateDecoder(
            latent_dim=latent_dim,
            state_dim=state_dim,
            hidden_dims=state_decoder_hidden_dims,
            activation=activation,
        )

        # Output decoder: 𝒟y(ψ) -> ỹ
        self.output_decoder = OutputDecoder(
            latent_dim=latent_dim,
            output_dim=output_dim,
            hidden_dims=output_decoder_hidden_dims,
            activation=activation,
        )

        # Constraint layer: 𝒫(x̃, ỹ) -> (x̂, ŷ)
        if constraint is not None:
            self.constraint = constraint
        else:
            self.constraint = CompositeConstraint()

    def encode(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """
        Encode state and input to latent state.

        Args:
            x: State (batch, state_dim)
            u: Input (batch, input_dim)

        Returns:
            Latent state ψ (batch, latent_dim)
        """
        return self.encoder(x, u)

    def decode(
        self,
        psi: torch.Tensor,
        x: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decode latent state to state and output.

        Args:
            psi: Latent state (batch, latent_dim)
            x: Current state (needed for some constraints)

        Returns:
            Tuple of (predicted state, predicted output)
        """
        x_tilde = self.state_decoder(psi)
        y_tilde = self.output_decoder(psi)

        # Apply constraints
        if isinstance(self.constraint, CompositeConstraint):
            x_hat, y_hat = self.constraint(x_tilde, y_tilde, x)
        else:
            x_hat = self.constraint(x_tilde) if hasattr(self.constraint, '__call__') else x_tilde
            y_hat = y_tilde

        return x_hat, y_hat

    def reconstruct(
        self,
        x: torch.Tensor,
        u: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Autoencoder reconstruction: ℰ -> 𝒟.

        Used for reconstruction loss.

        Args:
            x: State (batch, state_dim)
            u: Input (batch, input_dim)

        Returns:
            Reconstructed (state, output)
        """
        psi = self.encode(x, u)
        return self.decode(psi, x)

    def step(
        self,
        psi: torch.Tensor,
        u: Optional[torch.Tensor] = None,
        x: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single prediction step.

        Args:
            psi: Current latent state (batch, latent_dim)
            u: Control input (batch, input_dim) - if using input-dependent transition
            x: Current state (for constraints)

        Returns:
            Tuple of (next latent state, predicted state, predicted output)
        """
        if self.use_input_in_transition and u is not None:
            psi_next = self.state_transition(psi, u)
        else:
            psi_next = self.state_transition(psi)

        x_hat, y_hat = self.decode(psi_next, x)
        return psi_next, x_hat, y_hat

    def forward(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        prediction_horizon: int = 1,
        u_future: Optional[torch.Tensor] = None,
    ) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
        """
        Multi-step prediction.

        Args:
            x: Initial state (batch, state_dim)
            u: Current input (batch, input_dim)
            prediction_horizon: Number of steps to predict
            u_future: Future inputs (batch, prediction_horizon-1, input_dim)

        Returns:
            Dictionary with keys:
                - 'latent': Final latent state
                - 'x_pred': List of predicted states
                - 'y_pred': List of predicted outputs
                - 'x_recon': Reconstructed initial state
                - 'y_recon': Reconstructed initial output
        """
        # Encode initial state
        psi = self.encode(x, u)

        # Reconstruction of initial state (for reconstruction loss)
        x_recon, y_recon = self.decode(psi, x)

        # Multi-step prediction
        x_preds = []
        y_preds = []
        x_current = x

        for t in range(prediction_horizon):
            # Get input for this step
            if t == 0:
                u_t = u
            elif u_future is not None:
                u_t = u_future[:, t-1]
            else:
                u_t = u  # Use same input if future not provided

            psi, x_hat, y_hat = self.step(psi, u_t, x_current)
            x_preds.append(x_hat)
            y_preds.append(y_hat)
            x_current = x_hat

        return {
            'latent': psi,
            'x_pred': x_preds,
            'y_pred': y_preds,
            'x_recon': x_recon,
            'y_recon': y_recon,
        }

    def get_jacobians(
        self,
        x: torch.Tensor,
        u: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Jacobians for EKF.

        F = ∂x_{t+1}/∂x_t
        H = ∂y_t/∂x_t

        Uses automatic differentiation.

        Args:
            x: State (batch, state_dim)
            u: Input (batch, input_dim)

        Returns:
            Tuple of (F, H) Jacobian matrices
        """
        batch_size = x.shape[0]
        x = x.requires_grad_(True)

        # Forward pass
        psi = self.encode(x, u)
        psi_next = self.state_transition(psi)
        x_next, y = self.decode(psi_next, x)

        # Compute F = ∂x_{t+1}/∂x_t
        F_list = []
        for i in range(batch_size):
            F_i = torch.autograd.functional.jacobian(
                lambda xi: self._forward_x(xi, u[i:i+1]),
                x[i:i+1].squeeze(0)
            )
            F_list.append(F_i)
        F = torch.stack(F_list)

        # Compute H = ∂y_t/∂x_t
        H_list = []
        for i in range(batch_size):
            H_i = torch.autograd.functional.jacobian(
                lambda xi: self._forward_y(xi, u[i:i+1]),
                x[i:i+1].squeeze(0)
            )
            H_list.append(H_i)
        H = torch.stack(H_list)

        return F, H

    def _forward_x(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Helper for Jacobian computation."""
        x = x.unsqueeze(0) if x.dim() == 1 else x
        psi = self.encode(x, u)
        psi_next = self.state_transition(psi)
        x_next, _ = self.decode(psi_next)
        return x_next.squeeze(0)

    def _forward_y(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Helper for Jacobian computation."""
        x = x.unsqueeze(0) if x.dim() == 1 else x
        psi = self.encode(x, u)
        _, y = self.decode(psi)
        return y.squeeze(0)

    def get_trainable_params(
        self,
        include_encoder: bool = True,
        include_transition: bool = True,
        include_state_decoder: bool = True,
        include_output_decoder: bool = True,
        encoder_layers: Optional[List[int]] = None,
    ) -> List[nn.Parameter]:
        """
        Get trainable parameters (for ANIL partial fine-tuning).

        Args:
            include_encoder: Include encoder parameters
            include_transition: Include state transition parameters
            include_state_decoder: Include state decoder parameters
            include_output_decoder: Include output decoder parameters
            encoder_layers: Specific encoder layers to include (None = all)

        Returns:
            List of parameters
        """
        params = []

        if include_encoder:
            if encoder_layers is not None:
                params.extend(
                    self.encoder.encoder.get_layer_params(encoder_layers)
                )
            else:
                params.extend(self.encoder.parameters())

        if include_transition:
            params.extend(self.state_transition.parameters())

        if include_state_decoder:
            params.extend(self.state_decoder.parameters())

        if include_output_decoder:
            params.extend(self.output_decoder.parameters())

        return params
