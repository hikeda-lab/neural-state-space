"""
Model-Agnostic Meta-Learning (MAML) for Neural State-Space Models.

Based on: Finn et al., "Model-Agnostic Meta-Learning for Fast Adaptation
of Deep Networks", ICML 2017.

The MAML algorithm learns a set of network weights that can be rapidly
fine-tuned during inference using minimal adaptation data.

Inner loop: Task-specific adaptation
    ω^ℓ_m = ω^ℓ_{m-1} - β_in * ∇L_SSM(C^ℓ; ω^ℓ_{m-1})

Outer loop: Meta-optimization across tasks
    ω = ω - β_out * ∇Σ L_SSM(T^b; ω^b_m)
"""

import copy
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.optim import Adam, SGD


def clone_parameters(model: nn.Module) -> OrderedDict:
    """Clone model parameters."""
    return OrderedDict({
        name: param.clone()
        for name, param in model.named_parameters()
    })


def set_parameters(model: nn.Module, params: OrderedDict) -> None:
    """Set model parameters from ordered dict."""
    for name, param in model.named_parameters():
        param.data = params[name].data


class MAML:
    """
    Model-Agnostic Meta-Learning (MAML) trainer.

    Args:
        model: Neural state-space model
        loss_fn: Loss function
        inner_lr: Inner loop learning rate (β_in)
        outer_lr: Outer loop learning rate (β_out)
        inner_steps: Number of inner loop iterations (m)
        first_order: Use first-order approximation (FO-MAML)
        device: Device to use for training
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: Callable,
        inner_lr: float = 0.001,
        outer_lr: float = 0.001,
        inner_steps: int = 10,
        first_order: bool = False,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.loss_fn = loss_fn
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.inner_steps = inner_steps
        self.first_order = first_order
        self.device = device

        # Outer loop optimizer
        self.meta_optimizer = Adam(self.model.parameters(), lr=outer_lr)

    def inner_loop(
        self,
        context_data: Dict[str, torch.Tensor],
        params: Optional[OrderedDict] = None,
    ) -> Tuple[OrderedDict, List[float]]:
        """
        Perform inner loop adaptation on context data.

        Args:
            context_data: Context dataset C^ℓ for adaptation
            params: Initial parameters (None = use model params)

        Returns:
            Tuple of (adapted parameters, list of inner losses)
        """
        if params is None:
            params = clone_parameters(self.model)

        inner_losses = []

        for step in range(self.inner_steps):
            # Forward pass with current params
            loss = self._compute_loss_with_params(context_data, params)
            inner_losses.append(loss.item())

            # Compute gradients
            grads = torch.autograd.grad(
                loss,
                params.values(),
                create_graph=not self.first_order,
                allow_unused=True,
            )

            # Update parameters
            params = OrderedDict({
                name: param - self.inner_lr * (grad if grad is not None else torch.zeros_like(param))
                for (name, param), grad in zip(params.items(), grads)
            })

        return params, inner_losses

    def _compute_loss_with_params(
        self,
        data: Dict[str, torch.Tensor],
        params: OrderedDict,
    ) -> torch.Tensor:
        """
        Compute loss using functional forward pass with given parameters.

        Args:
            data: Input data dictionary
            params: Model parameters

        Returns:
            Loss value
        """
        # Temporarily set model parameters
        original_params = clone_parameters(self.model)
        set_parameters(self.model, params)

        # Forward pass
        output = self._forward_model(data)

        # Compute loss
        loss = self._compute_loss(output, data)

        # Restore original parameters
        set_parameters(self.model, original_params)

        return loss

    def _forward_model(
        self,
        data: Dict[str, torch.Tensor]
    ) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
        """
        Forward pass through model.

        Handles both NSSM_IO and NSSM_State cases.
        """
        if 'x' in data and 'u' in data:
            # Case II: State data
            output = self.model(
                x=data['x'],
                u=data['u'],
                prediction_horizon=data.get('horizon', 1),
                u_future=data.get('u_future'),
            )
        else:
            # Case I: I/O data
            _, predictions = self.model(
                u_history=data['u_history'],
                y_history=data['y_history'],
                prediction_horizon=data.get('horizon', 1),
            )
            output = {'y_pred': predictions}

        return output

    def _compute_loss(
        self,
        output: Dict[str, Union[torch.Tensor, List[torch.Tensor]]],
        data: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute loss based on output and target data."""
        if 'x_targets' in data:
            # Case II loss
            # Restructure targets: from list of (Hp, dim) to list of Hp tensors of (batch, dim)
            x_targets = self._restructure_targets(data['x_targets'])
            y_targets = self._restructure_targets(data['y_targets'])

            loss_dict = self.loss_fn(
                model_output=output,
                x_targets=x_targets,
                y_targets=y_targets,
                x_initial=data['x'],
            )
            return loss_dict['total']
        else:
            # Case I loss
            y_targets = self._restructure_targets(data['y_targets'])
            return self.loss_fn(
                y_predictions=output['y_pred'],
                y_targets=y_targets,
            )

    def _restructure_targets(
        self,
        targets: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        """
        Restructure targets from batch-first to horizon-first format.

        Input: List of batch_size tensors, each (Hp, dim)
        Output: List of Hp tensors, each (batch_size, dim)
        """
        if len(targets) == 0:
            return targets

        # Stack to (batch_size, Hp, dim)
        stacked = torch.stack(targets)

        # Transpose to (Hp, batch_size, dim)
        transposed = stacked.transpose(0, 1)

        # Convert back to list of Hp tensors
        return [transposed[h] for h in range(transposed.shape[0])]

    def meta_train_step(
        self,
        task_batch: List[Dict[str, Dict[str, torch.Tensor]]],
    ) -> Dict[str, float]:
        """
        Perform one meta-training step.

        Args:
            task_batch: List of tasks, each with 'context' and 'target' data

        Returns:
            Dictionary with loss values
        """
        self.meta_optimizer.zero_grad()

        batch_loss = 0.0
        batch_inner_losses = []

        for task in task_batch:
            context_data = task['context']
            target_data = task['target']

            # Move data to device
            context_data = self._to_device(context_data)
            target_data = self._to_device(target_data)

            # Inner loop: adapt to context data
            adapted_params, inner_losses = self.inner_loop(context_data)
            batch_inner_losses.append(inner_losses[-1])

            # Outer loop: evaluate on target data with adapted params
            target_loss = self._compute_loss_with_params(target_data, adapted_params)
            batch_loss = batch_loss + target_loss

        # Average over batch
        batch_loss = batch_loss / len(task_batch)

        # Outer loop update
        batch_loss.backward()
        self.meta_optimizer.step()

        return {
            'meta_loss': batch_loss.item(),
            'inner_loss': sum(batch_inner_losses) / len(batch_inner_losses),
        }

    def adapt(
        self,
        context_data: Dict[str, torch.Tensor],
        num_steps: Optional[int] = None,
    ) -> nn.Module:
        """
        Adapt model to new task using context data.

        This is used during meta-inference for a query system.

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

        # Create optimizer for adaptation
        adapt_optimizer = SGD(adapted_model.parameters(), lr=self.inner_lr)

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

        adapted_model.eval()
        return adapted_model

    def _forward_adapted_model(
        self,
        model: nn.Module,
        data: Dict[str, torch.Tensor],
    ) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
        """Forward pass through adapted model."""
        if 'x' in data and 'u' in data:
            output = model(
                x=data['x'],
                u=data['u'],
                prediction_horizon=data.get('horizon', 1),
                u_future=data.get('u_future'),
            )
        else:
            _, predictions = model(
                u_history=data['u_history'],
                y_history=data['y_history'],
                prediction_horizon=data.get('horizon', 1),
            )
            output = {'y_pred': predictions}
        return output

    def _to_device(
        self,
        data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Move data to device."""
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in data.items()
        }

    def train(
        self,
        train_tasks: List[Dict[str, Dict[str, torch.Tensor]]],
        val_tasks: Optional[List[Dict[str, Dict[str, torch.Tensor]]]] = None,
        epochs: int = 1000,
        batch_size: int = 32,
        eval_interval: int = 100,
        early_stopping_patience: int = 50,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """
        Full meta-training loop.

        Args:
            train_tasks: List of training tasks
            val_tasks: List of validation tasks (optional)
            epochs: Number of meta-training epochs
            batch_size: Number of tasks per batch
            eval_interval: Evaluate every N epochs
            early_stopping_patience: Stop if no improvement for N evals
            verbose: Print progress

        Returns:
            Training history
        """
        history = {
            'train_loss': [],
            'val_loss': [],
        }

        best_val_loss = float('inf')
        patience_counter = 0
        best_params = None

        for epoch in range(epochs):
            self.model.train()

            # Sample task batch
            batch_indices = torch.randperm(len(train_tasks))[:batch_size]
            task_batch = [train_tasks[i] for i in batch_indices]

            # Meta-training step
            metrics = self.meta_train_step(task_batch)
            history['train_loss'].append(metrics['meta_loss'])

            # Validation
            if val_tasks is not None and (epoch + 1) % eval_interval == 0:
                val_loss = self.evaluate(val_tasks)
                history['val_loss'].append(val_loss)

                if verbose:
                    print(f"Epoch {epoch+1}/{epochs} - "
                          f"Train Loss: {metrics['meta_loss']:.6f}, "
                          f"Val Loss: {val_loss:.6f}")

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_params = clone_parameters(self.model)
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        if verbose:
                            print(f"Early stopping at epoch {epoch+1}")
                        break

            elif verbose and (epoch + 1) % eval_interval == 0:
                print(f"Epoch {epoch+1}/{epochs} - "
                      f"Train Loss: {metrics['meta_loss']:.6f}")

        # Restore best parameters
        if best_params is not None:
            set_parameters(self.model, best_params)

        return history

    def evaluate(
        self,
        tasks: List[Dict[str, Dict[str, torch.Tensor]]],
    ) -> float:
        """
        Evaluate model on tasks.

        Args:
            tasks: List of tasks with context and target data

        Returns:
            Average loss across tasks
        """
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for task in tasks:
                context_data = self._to_device(task['context'])
                target_data = self._to_device(task['target'])

                # Adapt to context (with gradients for proper eval)
                with torch.enable_grad():
                    adapted_params, _ = self.inner_loop(context_data)

                # Evaluate on target
                with torch.enable_grad():
                    loss = self._compute_loss_with_params(target_data, adapted_params)
                total_loss += loss.item()

        return total_loss / len(tasks)

    def save(self, path: str) -> None:
        """Save model and optimizer state."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.meta_optimizer.state_dict(),
            'inner_lr': self.inner_lr,
            'outer_lr': self.outer_lr,
            'inner_steps': self.inner_steps,
        }, path)

    def load(self, path: str) -> None:
        """Load model and optimizer state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.meta_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.inner_lr = checkpoint['inner_lr']
        self.outer_lr = checkpoint['outer_lr']
        self.inner_steps = checkpoint['inner_steps']
