"""
Van der Pol Oscillator Example.

Demonstrates meta-learning for neural state-space models using
a family of Van der Pol oscillators with varying damping parameter.

System dynamics:
    ẋ₁ = x₂
    ẋ₂ = θx₂(1 - x₁²) - x₁
    y = x

where θ is the damping parameter sampled from U([0.5, 2]).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from nssm.models.nssm import NSSM_State
from nssm.losses import NSSMLoss_State
from nssm.meta_learning.maml import MAML
from nssm.meta_learning.anil import ANIL, create_anil_config
from nssm.utils import SystemTrajectory, split_source_query, normalize_data


def van_der_pol_dynamics(
    x: np.ndarray,
    theta: float,
) -> np.ndarray:
    """
    Van der Pol oscillator dynamics.

    Args:
        x: State [x1, x2]
        theta: Damping parameter

    Returns:
        State derivative [dx1, dx2]
    """
    x1, x2 = x
    dx1 = x2
    dx2 = theta * x2 * (1 - x1**2) - x1
    return np.array([dx1, dx2])


def simulate_van_der_pol(
    theta: float,
    x0: np.ndarray,
    T: float,
    dt: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate Van der Pol oscillator using forward Euler.

    Args:
        theta: Damping parameter
        x0: Initial state
        T: Total simulation time
        dt: Time step

    Returns:
        Tuple of (states, inputs, outputs)
    """
    n_steps = int(T / dt)
    states = np.zeros((n_steps, 2))
    states[0] = x0

    for t in range(n_steps - 1):
        dx = van_der_pol_dynamics(states[t], theta)
        states[t + 1] = states[t] + dt * dx

    # No input for unforced system
    inputs = np.zeros((n_steps, 1))

    # Output is the full state
    outputs = states.copy()

    return states, inputs, outputs


def generate_source_systems(
    n_systems: int,
    theta_range: Tuple[float, float] = (0.5, 2.0),
    T_range: Tuple[float, float] = (10.0, 40.0),
    seed: int = 42,
) -> List[SystemTrajectory]:
    """
    Generate trajectories from source Van der Pol systems.

    Args:
        n_systems: Number of source systems
        theta_range: Range for damping parameter
        T_range: Range for simulation time
        seed: Random seed

    Returns:
        List of system trajectories
    """
    np.random.seed(seed)

    trajectories = []

    for i in range(n_systems):
        # Sample damping parameter
        theta = np.random.uniform(*theta_range)

        # Sample initial condition
        x0 = np.random.uniform(-1, 1, size=2)

        # Sample simulation time
        T = np.random.uniform(*T_range)

        # Simulate
        states, inputs, outputs = simulate_van_der_pol(theta, x0, T)

        # Create trajectory
        traj = SystemTrajectory(
            states=torch.tensor(states, dtype=torch.float32),
            inputs=torch.tensor(inputs, dtype=torch.float32),
            outputs=torch.tensor(outputs, dtype=torch.float32),
            system_id=i,
        )
        trajectories.append(traj)

    return trajectories


def create_task_from_trajectory(
    traj: SystemTrajectory,
    context_ratio: float = 0.4,
    prediction_horizon: int = 5,
    batch_size: int = 32,
) -> dict:
    """
    Create meta-learning task from trajectory.

    Args:
        traj: System trajectory
        context_ratio: Fraction for context data
        prediction_horizon: Steps to predict
        batch_size: Batch size

    Returns:
        Task dictionary with context and target data
    """
    T = len(traj)
    Hp = prediction_horizon

    context_len = int(T * context_ratio)

    # Context data indices
    ctx_indices = list(range(0, context_len - Hp))
    if len(ctx_indices) > batch_size:
        ctx_indices = np.random.choice(ctx_indices, batch_size, replace=False)

    # Target data indices
    tgt_indices = list(range(context_len, T - Hp))
    if len(tgt_indices) > batch_size:
        tgt_indices = np.random.choice(tgt_indices, batch_size, replace=False)

    # Build context data
    context_x = traj.states[ctx_indices]
    context_u = traj.inputs[ctx_indices]
    context_x_targets = [traj.states[i+1:i+1+Hp] for i in ctx_indices]
    context_y_targets = [traj.outputs[i+1:i+1+Hp] for i in ctx_indices]

    # Build target data
    target_x = traj.states[tgt_indices]
    target_u = traj.inputs[tgt_indices]
    target_x_targets = [traj.states[i+1:i+1+Hp] for i in tgt_indices]
    target_y_targets = [traj.outputs[i+1:i+1+Hp] for i in tgt_indices]

    return {
        'context': {
            'x': context_x,
            'u': context_u,
            'x_targets': context_x_targets,
            'y_targets': context_y_targets,
            'horizon': Hp,
        },
        'target': {
            'x': target_x,
            'u': target_u,
            'x_targets': target_x_targets,
            'y_targets': target_y_targets,
            'horizon': Hp,
        },
    }


def main():
    """Main function to run the Van der Pol example."""

    print("=" * 60)
    print("Van der Pol Oscillator - Meta-Learning for NSSM")
    print("=" * 60)

    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Configuration
    n_source_systems = 200
    n_query_systems = 20
    state_dim = 2
    input_dim = 1
    output_dim = 2
    latent_dim = 128
    prediction_horizon = 5

    # Generate trajectories
    print("\n[1] Generating system trajectories...")
    all_trajectories = generate_source_systems(
        n_systems=n_source_systems + n_query_systems,
        seed=42,
    )

    # Split into source and query
    source_trajs, query_trajs = split_source_query(
        all_trajectories,
        query_ratio=n_query_systems / (n_source_systems + n_query_systems),
        seed=42,
    )
    print(f"    Source systems: {len(source_trajs)}")
    print(f"    Query systems: {len(query_trajs)}")

    # Normalize data
    print("\n[2] Normalizing data...")
    source_trajs, stats = normalize_data(source_trajs)
    query_trajs, _ = normalize_data(query_trajs, stats)

    # Create model
    print("\n[3] Creating NSSM model...")
    model = NSSM_State(
        state_dim=state_dim,
        input_dim=input_dim,
        output_dim=output_dim,
        latent_dim=latent_dim,
        encoder_hidden_dims=[256, 128, 128, 64, 32],
        state_decoder_hidden_dims=[128, 64, 128, 256],
        output_decoder_hidden_dims=[128, 64, 128, 256],
        transition_hidden_dims=[256, 256, 256, 256, 256, 256],
        activation="elu",
    )
    print(f"    Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create loss function
    loss_fn = NSSMLoss_State(
        recon_weight=1.0,
        pred_x_weight=1.0,
        pred_y_weight=1.0,
    )

    # Create MAML trainer
    print("\n[4] Setting up MAML meta-learning...")
    maml = MAML(
        model=model,
        loss_fn=loss_fn,
        inner_lr=0.01,
        outer_lr=0.001,
        inner_steps=10,
        first_order=True,  # Use FO-MAML for efficiency
        device=device,
    )

    # Create training tasks
    print("\n[5] Creating training tasks...")
    train_tasks = []
    for traj in source_trajs:
        task = create_task_from_trajectory(
            traj,
            context_ratio=0.4,
            prediction_horizon=prediction_horizon,
            batch_size=32,
        )
        train_tasks.append(task)

    # Create validation tasks
    val_tasks = []
    for traj in query_trajs[:5]:  # Use 5 query systems for validation
        task = create_task_from_trajectory(
            traj,
            context_ratio=0.4,
            prediction_horizon=prediction_horizon,
            batch_size=32,
        )
        val_tasks.append(task)

    # Meta-training
    print("\n[6] Meta-training...")
    n_epochs = 100  # Reduced for demo
    batch_size = 32

    for epoch in range(n_epochs):
        # Sample task batch
        batch_indices = np.random.choice(len(train_tasks), batch_size, replace=False)
        task_batch = [train_tasks[i] for i in batch_indices]

        # Meta-training step
        metrics = maml.meta_train_step(task_batch)

        if (epoch + 1) % 10 == 0:
            val_loss = maml.evaluate(val_tasks)
            print(f"    Epoch {epoch+1}/{n_epochs} - "
                  f"Train Loss: {metrics['meta_loss']:.6f}, "
                  f"Val Loss: {val_loss:.6f}")

    # Test on query system
    print("\n[7] Testing on query system...")
    test_traj = query_trajs[-1]  # Last query system
    test_task = create_task_from_trajectory(
        test_traj,
        context_ratio=0.4,
        prediction_horizon=prediction_horizon,
    )

    # Adapt to query system
    print("    Adapting to query system...")
    adapted_model = maml.adapt(
        test_task['context'],
        num_steps=40,
    )

    # Evaluate
    adapted_model.eval()
    with torch.no_grad():
        test_x = test_task['target']['x'].to(device)
        test_u = test_task['target']['u'].to(device)

        output = adapted_model(
            x=test_x,
            u=test_u,
            prediction_horizon=prediction_horizon,
        )

        # Compute error
        x_preds = torch.stack(output['x_pred'])  # (Hp, batch, state_dim)
        x_targets = torch.stack([t.to(device) for t in test_task['target']['x_targets']])

        mse = torch.mean((x_preds - x_targets.permute(1, 0, 2)) ** 2)
        print(f"    Test MSE: {mse.item():.6f}")

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
