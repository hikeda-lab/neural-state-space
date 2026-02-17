"""
Almost No Inner Loop (ANIL) Meta-Learning for Neural State-Space Models.

Based on: Raghu et al., "Rapid Learning or Feature Reuse? Towards Understanding
the Effectiveness of MAML", ICLR 2020.

ANIL separates the network into:
- Base learner: Parameters fixed after meta-training (feature extractor)
- Meta learner: Parameters adapted in inner loop (task-specific)

Key insight: The early encoder layers learn reusable features across tasks,
while later layers and the state transition need task-specific adaptation.
"""

import copy
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn
from torch.optim import Adam, SGD

from .maml import MAML, clone_parameters, set_parameters


class ANIL(MAML):
    """
    Almost No Inner Loop (ANIL) meta-learning.

    Only updates a subset of parameters in the inner loop, while all
    parameters are updated in the outer loop.

    Args:
        model: Neural state-space model
        loss_fn: Loss function
        inner_params: Set of parameter names to update in inner loop
            If None, defaults to last encoder layers + state transition
        inner_lr: Inner loop learning rate (β_in)
        outer_lr: Outer loop learning rate (β_out)
        inner_steps: Number of inner loop iterations (m)
        first_order: Use first-order approximation
        device: Device for training
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: Callable,
        inner_params: Optional[Set[str]] = None,
        inner_lr: float = 0.001,
        outer_lr: float = 0.001,
        inner_steps: int = 10,
        first_order: bool = False,
        device: str = "cpu",
    ):
        super().__init__(
            model=model,
            loss_fn=loss_fn,
            inner_lr=inner_lr,
            outer_lr=outer_lr,
            inner_steps=inner_steps,
            first_order=first_order,
            device=device,
        )

        # Determine which parameters to adapt in inner loop
        if inner_params is None:
            self.inner_params = self._get_default_inner_params()
        else:
            self.inner_params = inner_params

        print(f"ANIL: Inner loop params ({len(self.inner_params)}): "
              f"{list(self.inner_params)[:5]}...")

    def _get_default_inner_params(self) -> Set[str]:
        """
        Get default parameters for inner loop adaptation.

        Based on paper findings:
        - Fix early encoder layers (feature extraction)
        - Adapt later encoder layers + state transition + decoders
        """
        inner_params = set()

        for name, _ in self.model.named_parameters():
            # Include state transition parameters
            if 'state_transition' in name:
                inner_params.add(name)

            # Include decoder parameters
            if 'decoder' in name:
                inner_params.add(name)

            # Include later encoder layers (heuristic: layers with larger indices)
            if 'encoder' in name:
                # Try to extract layer number
                parts = name.split('.')
                for part in parts:
                    if part.isdigit():
                        layer_idx = int(part)
                        # Adapt layers 4, 5, ... (later half)
                        if layer_idx >= 4:
                            inner_params.add(name)
                        break
                else:
                    # If no layer number found, include by default
                    inner_params.add(name)

        return inner_params

    def inner_loop(
        self,
        context_data: Dict[str, torch.Tensor],
        params: Optional[OrderedDict] = None,
    ) -> Tuple[OrderedDict, List[float]]:
        """
        Perform inner loop adaptation on context data.

        Only updates parameters in self.inner_params.

        Args:
            context_data: Context dataset C^ℓ for adaptation
            params: Initial parameters (None = use model params)

        Returns:
            Tuple of (adapted parameters, list of inner losses)
        """
        if params is None:
            params = clone_parameters(self.model)

        inner_losses = []

        # Separate inner and outer params
        inner_param_dict = OrderedDict({
            name: param for name, param in params.items()
            if name in self.inner_params
        })
        outer_param_dict = OrderedDict({
            name: param for name, param in params.items()
            if name not in self.inner_params
        })

        for step in range(self.inner_steps):
            # Combine params for forward pass
            combined_params = OrderedDict()
            combined_params.update(outer_param_dict)
            combined_params.update(inner_param_dict)

            # Forward pass with current params
            loss = self._compute_loss_with_params(context_data, combined_params)
            inner_losses.append(loss.item())

            # Compute gradients only for inner params
            inner_param_values = list(inner_param_dict.values())
            grads = torch.autograd.grad(
                loss,
                inner_param_values,
                create_graph=not self.first_order,
                allow_unused=True,
            )

            # Update only inner parameters
            inner_param_dict = OrderedDict({
                name: param - self.inner_lr * (grad if grad is not None else torch.zeros_like(param))
                for (name, param), grad in zip(inner_param_dict.items(), grads)
            })

        # Combine final params
        final_params = OrderedDict()
        final_params.update(outer_param_dict)
        final_params.update(inner_param_dict)

        return final_params, inner_losses

    def adapt(
        self,
        context_data: Dict[str, torch.Tensor],
        num_steps: Optional[int] = None,
    ) -> nn.Module:
        """
        Adapt model to new task using context data.

        Only adapts parameters in self.inner_params.

        Args:
            context_data: Context data from query system
            num_steps: Number of adaptation steps (None = use inner_steps)

        Returns:
            Adapted model
        """
        if num_steps is None:
            num_steps = self.inner_steps

        # Move data to device
        context_data = self._to_device(context_data)

        # Create copy of model for adaptation
        adapted_model = copy.deepcopy(self.model)
        adapted_model.train()

        # Get only inner params for optimizer
        inner_params_to_optimize = [
            param for name, param in adapted_model.named_parameters()
            if name in self.inner_params
        ]

        # Freeze outer params
        for name, param in adapted_model.named_parameters():
            if name not in self.inner_params:
                param.requires_grad = False

        # Create optimizer for adaptation (only inner params)
        adapt_optimizer = SGD(inner_params_to_optimize, lr=self.inner_lr)

        # Adaptation loop
        for step in range(num_steps):
            adapt_optimizer.zero_grad()

            # Forward pass
            output = self._forward_adapted_model(adapted_model, context_data)

            # Compute loss
            loss = self._compute_loss(output, context_data)

            # Backward pass
            loss.backward()
            adapt_optimizer.step()

        # Unfreeze all params
        for param in adapted_model.parameters():
            param.requires_grad = True

        adapted_model.eval()
        return adapted_model

    @classmethod
    def from_layer_config(
        cls,
        model: nn.Module,
        loss_fn: Callable,
        fix_encoder_layers: List[int],
        adapt_encoder_layers: List[int],
        adapt_state_transition: bool = True,
        adapt_decoders: bool = True,
        **kwargs,
    ) -> "ANIL":
        """
        Create ANIL instance from layer configuration.

        This provides a more intuitive interface matching the paper's
        notation (e.g., ANIL_FixEnc123_AdaptEnc45S).

        Args:
            model: Neural state-space model
            loss_fn: Loss function
            fix_encoder_layers: Encoder layer indices to fix
            adapt_encoder_layers: Encoder layer indices to adapt
            adapt_state_transition: Whether to adapt state transition
            adapt_decoders: Whether to adapt decoders

        Returns:
            ANIL instance
        """
        inner_params = set()

        for name, _ in model.named_parameters():
            # Check encoder layers
            if 'encoder' in name:
                for layer_idx in adapt_encoder_layers:
                    if f'.{layer_idx}.' in name or f'[{layer_idx}]' in name:
                        inner_params.add(name)
                        break

            # State transition
            if adapt_state_transition and 'state_transition' in name:
                inner_params.add(name)

            # Decoders
            if adapt_decoders and 'decoder' in name:
                inner_params.add(name)

        return cls(
            model=model,
            loss_fn=loss_fn,
            inner_params=inner_params,
            **kwargs,
        )


def create_anil_config(
    encoder_layers: int = 7,
    fix_first_n: int = 3,
    adapt_state_transition: bool = True,
) -> Dict[str, List[int]]:
    """
    Create ANIL configuration.

    Helper function to create layer configurations matching the paper's
    experimental setup.

    Args:
        encoder_layers: Total number of encoder layers
        fix_first_n: Number of initial encoder layers to fix
        adapt_state_transition: Whether to adapt state transition

    Returns:
        Configuration dictionary
    """
    fix_layers = list(range(fix_first_n))
    adapt_layers = list(range(fix_first_n, encoder_layers))

    return {
        'fix_encoder_layers': fix_layers,
        'adapt_encoder_layers': adapt_layers,
        'adapt_state_transition': adapt_state_transition,
        'adapt_decoders': True,
    }
