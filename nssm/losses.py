"""
Loss Functions for Neural State-Space Models.

Implements loss functions from Equations (3) and (5) in the paper:
- Case I (I/O): L_SSM^{uy} = MSE(y, ŷ)
- Case II (State): L_SSM^{uxy} = L_recon + L_pred,x + L_pred,y
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Union


class MSELoss(nn.Module):
    """Mean Squared Error loss with optional reduction."""

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction
        self.mse = nn.MSELoss(reduction=reduction)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        return self.mse(pred, target)


class MultiStepMSELoss(nn.Module):
    """
    Multi-step MSE loss for sequence predictions.

    L = (1/H_p) * Σ_{k=1}^{H_p} MSE(y_{t+k}, ŷ_{t+k})

    Args:
        reduction: Reduction method ('mean', 'sum', 'none')
        weights: Optional weights for each prediction step
    """

    def __init__(
        self,
        reduction: str = "mean",
        weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.reduction = reduction
        self.weights = weights

    def forward(
        self,
        predictions: List[torch.Tensor],
        targets: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute multi-step MSE loss.

        Args:
            predictions: List of predictions [ŷ_{t+1}, ŷ_{t+2}, ..., ŷ_{t+H_p}]
            targets: List of targets [y_{t+1}, y_{t+2}, ..., y_{t+H_p}]

        Returns:
            Multi-step MSE loss
        """
        assert len(predictions) == len(targets), "Prediction and target lengths must match"

        horizon = len(predictions)
        losses = []

        for k in range(horizon):
            step_loss = torch.mean((predictions[k] - targets[k]) ** 2)
            if self.weights is not None:
                step_loss = step_loss * self.weights[k]
            losses.append(step_loss)

        total_loss = torch.stack(losses)

        if self.reduction == "mean":
            return total_loss.mean()
        elif self.reduction == "sum":
            return total_loss.sum()
        else:
            return total_loss


class ReconstructionLoss(nn.Module):
    """
    Reconstruction loss for autoencoder consistency.

    L_recon = MSE(x, 𝒫 ∘ 𝒟x ∘ ℰ(x, u))

    Ensures lifting encoder and de-lifting decoder are consistent.
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.mse = nn.MSELoss(reduction=reduction)

    def forward(
        self,
        x_original: torch.Tensor,
        x_reconstructed: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute reconstruction loss.

        Args:
            x_original: Original state (batch, state_dim)
            x_reconstructed: Reconstructed state (batch, state_dim)

        Returns:
            Reconstruction loss
        """
        return self.mse(x_original, x_reconstructed)


class NSSMLoss_IO(nn.Module):
    """
    Loss function for Case I NSSM (input-output data).

    L_SSM^{uy} = MSE_{t:t+H_p-1}(y_{t+1}, ŷ_{t+1})

    Args:
        reduction: Reduction method
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.multi_step_mse = MultiStepMSELoss(reduction=reduction)

    def forward(
        self,
        y_predictions: List[torch.Tensor],
        y_targets: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute Case I loss.

        Args:
            y_predictions: List of output predictions
            y_targets: List of target outputs

        Returns:
            Total loss
        """
        return self.multi_step_mse(y_predictions, y_targets)


class NSSMLoss_State(nn.Module):
    """
    Loss function for Case II NSSM (state-input-output data).

    L_SSM^{uxy} = L_recon + L_pred,x + L_pred,y

    where:
        L_recon = MSE(x, 𝒫 ∘ 𝒟x ∘ ℰ(x, u))
        L_pred,x = MSE_{t:t+H_p-1}(x_{t+1}, x̂_{t+1})
        L_pred,y = MSE_{t:t+H_p-1}(y_{t+1}, ŷ_{t+1})

    Args:
        recon_weight: Weight for reconstruction loss
        pred_x_weight: Weight for state prediction loss
        pred_y_weight: Weight for output prediction loss
        reduction: Reduction method
    """

    def __init__(
        self,
        recon_weight: float = 1.0,
        pred_x_weight: float = 1.0,
        pred_y_weight: float = 1.0,
        reduction: str = "mean",
    ):
        super().__init__()

        self.recon_weight = recon_weight
        self.pred_x_weight = pred_x_weight
        self.pred_y_weight = pred_y_weight

        self.recon_loss = ReconstructionLoss(reduction=reduction)
        self.multi_step_mse = MultiStepMSELoss(reduction=reduction)

    def forward(
        self,
        model_output: Dict[str, Union[torch.Tensor, List[torch.Tensor]]],
        x_targets: List[torch.Tensor],
        y_targets: List[torch.Tensor],
        x_initial: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute Case II loss.

        Args:
            model_output: Output from NSSM_State.forward()
            x_targets: List of target states
            y_targets: List of target outputs
            x_initial: Initial state for reconstruction loss

        Returns:
            Dictionary with individual losses and total
        """
        # Reconstruction loss
        L_recon = self.recon_loss(x_initial, model_output['x_recon'])

        # State prediction loss
        L_pred_x = self.multi_step_mse(model_output['x_pred'], x_targets)

        # Output prediction loss
        L_pred_y = self.multi_step_mse(model_output['y_pred'], y_targets)

        # Total loss
        total = (
            self.recon_weight * L_recon +
            self.pred_x_weight * L_pred_x +
            self.pred_y_weight * L_pred_y
        )

        return {
            'total': total,
            'recon': L_recon,
            'pred_x': L_pred_x,
            'pred_y': L_pred_y,
        }


class NSSMLoss(nn.Module):
    """
    Unified loss function for NSSM.

    Automatically selects appropriate loss based on data type.

    Args:
        case: 'io' for Case I, 'state' for Case II
        recon_weight: Weight for reconstruction loss (Case II only)
        pred_x_weight: Weight for state prediction loss (Case II only)
        pred_y_weight: Weight for output prediction loss
    """

    def __init__(
        self,
        case: str = "state",
        recon_weight: float = 1.0,
        pred_x_weight: float = 1.0,
        pred_y_weight: float = 1.0,
    ):
        super().__init__()

        self.case = case.lower()

        if self.case == "io":
            self.loss_fn = NSSMLoss_IO()
        elif self.case == "state":
            self.loss_fn = NSSMLoss_State(
                recon_weight=recon_weight,
                pred_x_weight=pred_x_weight,
                pred_y_weight=pred_y_weight,
            )
        else:
            raise ValueError(f"Unknown case: {case}. Choose 'io' or 'state'")

    def forward(self, *args, **kwargs):
        return self.loss_fn(*args, **kwargs)


def compute_fit_percentage(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
) -> float:
    """
    Compute goodness-of-fit percentage.

    Fit(%) = 100 * (1 - ||y - ŷ|| / ||y - ȳ||)

    Args:
        y_true: True output
        y_pred: Predicted output

    Returns:
        Fit percentage
    """
    y_mean = y_true.mean(dim=0, keepdim=True)
    numerator = torch.norm(y_true - y_pred)
    denominator = torch.norm(y_true - y_mean)

    fit = 100 * (1 - numerator / denominator)
    return fit.item()


def compute_rmse(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
) -> float:
    """
    Compute Root Mean Squared Error.

    RMSE = sqrt((1/N) * Σ(y - ŷ)²)

    Args:
        y_true: True output
        y_pred: Predicted output

    Returns:
        RMSE value
    """
    mse = torch.mean((y_true - y_pred) ** 2)
    return torch.sqrt(mse).item()


def compute_sse(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
) -> float:
    """
    Compute Sum of Squared Errors.

    SSE = Σ||y - ŷ||²

    Args:
        y_true: True output
        y_pred: Predicted output

    Returns:
        SSE value
    """
    return torch.sum((y_true - y_pred) ** 2).item()
