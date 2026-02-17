"""
Bouc-Wen Hysteretic System Example.

Demonstrates meta-learning for neural state-space models using
a family of Bouc-Wen hysteretic oscillators with varying parameters.

This example uses Case I (input-output data only) since hysteretic
state is typically not measurable.

System dynamics:
    mẍ + cẋ + αkx + (1-α)kz = u
    ż = ẋ(A - (β|ẋ||z|^(n-1) + γ|z|^n)z)

where z is the unmeasurable hysteretic state.

Output: y = x (displacement only)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from nssm.models.nssm import NSSM_IO
from nssm.losses import NSSMLoss_IO
from nssm.meta_learning.maml import MAML
from nssm.utils import SystemTrajectory, split_source_query, normalize_data


def bouc_wen_dynamics(
    state: np.ndarray,
    u: float,
    params: dict,
) -> np.ndarray:
    """
    Bouc-Wen hysteretic oscillator dynamics.

    Args:
        state: State [x, x_dot, z] (displacement, velocity, hysteretic state)
        u: External force input
        params: System parameters dict

    Returns:
        State derivative [x_dot, x_ddot, z_dot]
    """
    x, x_dot, z = state

    # Extract parameters
    m = params.get('m', 1.0)
    c = params.get('c', 0.1)
    k = params.get('k', 1.0)
    alpha = params.get('alpha', 0.5)
    A = params.get('A', 1.0)
    beta = params.get('beta', 0.5)
    gamma = params.get('gamma', 0.5)
    n = params.get('n', 1)  # Use integer n=1 for standard Bouc-Wen

    # Restoring force
    f_r = alpha * k * x + (1 - alpha) * k * z

    # Acceleration
    x_ddot = (u - c * x_dot - f_r) / m

    # Hysteretic state evolution (standard form with n=1)
    # z_dot = x_dot * (A - (beta * sign(x_dot * z) + gamma) * |z|^n * z)
    # Simplified for n=1: z_dot = x_dot * (A - (beta + gamma * sign(x_dot * z)) * |z|)
    abs_z = np.abs(z) + 1e-10  # Small epsilon for numerical stability
    sign_term = np.sign(x_dot * z)
    z_dot = x_dot * (A - (beta + gamma * sign_term) * abs_z)

    return np.array([x_dot, x_ddot, z_dot])


def simulate_bouc_wen(
    params: dict,
    u_sequence: np.ndarray,
    x0: np.ndarray,
    dt: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate Bouc-Wen system using RK4 integration.

    Args:
        params: System parameters
        u_sequence: Input force sequence (T,)
        x0: Initial state [x, x_dot, z]
        dt: Time step

    Returns:
        Tuple of (states, inputs, outputs)
    """
    T = len(u_sequence)
    states = np.zeros((T, 3))
    states[0] = x0

    for t in range(T - 1):
        u = u_sequence[t]
        state = states[t]

        # RK4 integration
        k1 = bouc_wen_dynamics(state, u, params)
        k2 = bouc_wen_dynamics(state + 0.5*dt*k1, u, params)
        k3 = bouc_wen_dynamics(state + 0.5*dt*k2, u, params)
        k4 = bouc_wen_dynamics(state + dt*k3, u, params)

        states[t + 1] = state + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)

    # Inputs reshaped to (T, 1)
    inputs = u_sequence.reshape(-1, 1)

    # Output is only displacement (not velocity or hysteretic state)
    outputs = states[:, 0:1]

    return states, inputs, outputs


def generate_input_signal(
    T: int,
    dt: float,
    signal_type: str = "mixed",
    seed: int = None,
) -> np.ndarray:
    """
    Generate input excitation signal.

    Args:
        T: Number of time steps
        dt: Time step
        signal_type: Type of signal ('sine', 'chirp', 'random', 'mixed')
        seed: Random seed

    Returns:
        Input signal (T,)
    """
    if seed is not None:
        np.random.seed(seed)

    t = np.arange(T) * dt

    if signal_type == "sine":
        # Multi-frequency sinusoidal
        freq = np.random.uniform(0.5, 2.0)
        amplitude = np.random.uniform(0.5, 2.0)
        u = amplitude * np.sin(2 * np.pi * freq * t)

    elif signal_type == "chirp":
        # Chirp signal (frequency sweep)
        f0 = np.random.uniform(0.1, 0.5)
        f1 = np.random.uniform(1.0, 3.0)
        amplitude = np.random.uniform(0.5, 2.0)
        u = amplitude * np.sin(2 * np.pi * (f0 + (f1-f0)*t/(T*dt)) * t)

    elif signal_type == "random":
        # Filtered random noise
        u_raw = np.random.randn(T)
        # Simple moving average filter
        window = int(0.1 / dt)
        u = np.convolve(u_raw, np.ones(window)/window, mode='same')
        u = u * np.random.uniform(1.0, 3.0)

    else:  # mixed
        # Combination of signals
        components = []

        # Sinusoidal components
        n_sines = np.random.randint(1, 4)
        for _ in range(n_sines):
            freq = np.random.uniform(0.2, 2.0)
            amp = np.random.uniform(0.3, 1.0)
            phase = np.random.uniform(0, 2*np.pi)
            components.append(amp * np.sin(2*np.pi*freq*t + phase))

        # Random component
        noise = np.random.randn(T) * 0.2
        window = int(0.05 / dt)
        noise = np.convolve(noise, np.ones(window)/window, mode='same')
        components.append(noise)

        u = sum(components)

    return u


def generate_source_systems(
    n_systems: int,
    T_range: Tuple[int, int] = (500, 2000),
    dt: float = 0.01,
    seed: int = 42,
) -> List[SystemTrajectory]:
    """
    Generate trajectories from source Bouc-Wen systems.

    Args:
        n_systems: Number of source systems
        T_range: Range for trajectory length
        dt: Time step
        seed: Random seed

    Returns:
        List of system trajectories
    """
    np.random.seed(seed)

    trajectories = []

    for i in range(n_systems):
        # Sample system parameters (varying around nominal)
        params = {
            'm': np.random.uniform(0.8, 1.2),
            'c': np.random.uniform(0.05, 0.2),
            'k': np.random.uniform(0.8, 1.2),
            'alpha': np.random.uniform(0.3, 0.7),
            'A': np.random.uniform(0.8, 1.2),
            'beta': np.random.uniform(0.3, 0.7),
            'gamma': np.random.uniform(0.3, 0.7),
            'n': np.random.uniform(0.8, 1.2),
        }

        # Sample trajectory length
        T = np.random.randint(*T_range)

        # Generate input signal
        signal_type = np.random.choice(['sine', 'chirp', 'random', 'mixed'])
        u_sequence = generate_input_signal(T, dt, signal_type, seed=seed+i)

        # Sample initial condition (near equilibrium)
        x0 = np.array([
            np.random.uniform(-0.1, 0.1),  # x
            np.random.uniform(-0.1, 0.1),  # x_dot
            0.0,  # z starts at 0
        ])

        # Simulate
        states, inputs, outputs = simulate_bouc_wen(params, u_sequence, x0, dt)

        # Create trajectory (only store inputs and outputs for Case I)
        traj = SystemTrajectory(
            states=None,  # States not used in Case I
            inputs=torch.tensor(inputs, dtype=torch.float32),
            outputs=torch.tensor(outputs, dtype=torch.float32),
            system_id=i,
        )
        trajectories.append(traj)

    return trajectories


def create_task_from_trajectory(
    traj: SystemTrajectory,
    context_ratio: float = 0.4,
    history_len: int = 20,
    prediction_horizon: int = 10,
    batch_size: int = 32,
) -> dict:
    """
    Create meta-learning task from trajectory for Case I (I/O data).

    Args:
        traj: System trajectory
        context_ratio: Fraction for context data
        history_len: History window length
        prediction_horizon: Steps to predict
        batch_size: Batch size

    Returns:
        Task dictionary with context and target data
    """
    T = len(traj)
    H = history_len
    Hp = prediction_horizon

    context_len = int(T * context_ratio)

    # Context data indices
    ctx_indices = list(range(H, context_len - Hp))
    if len(ctx_indices) > batch_size:
        ctx_indices = np.random.choice(ctx_indices, batch_size, replace=False)

    # Target data indices
    tgt_indices = list(range(context_len + H, T - Hp))
    if len(tgt_indices) > batch_size:
        tgt_indices = np.random.choice(tgt_indices, batch_size, replace=False)

    # Build context data
    context_u_history = torch.stack([traj.inputs[i-H:i] for i in ctx_indices])
    context_y_history = torch.stack([traj.outputs[i-H:i] for i in ctx_indices])
    context_y_targets = [traj.outputs[i:i+Hp] for i in ctx_indices]

    # Build target data
    target_u_history = torch.stack([traj.inputs[i-H:i] for i in tgt_indices])
    target_y_history = torch.stack([traj.outputs[i-H:i] for i in tgt_indices])
    target_y_targets = [traj.outputs[i:i+Hp] for i in tgt_indices]

    return {
        'context': {
            'u_history': context_u_history,
            'y_history': context_y_history,
            'y_targets': context_y_targets,
            'horizon': Hp,
        },
        'target': {
            'u_history': target_u_history,
            'y_history': target_y_history,
            'y_targets': target_y_targets,
            'horizon': Hp,
        },
    }


def main():
    """Main function to run the Bouc-Wen example."""

    print("=" * 60)
    print("Bouc-Wen Hysteretic System - Meta-Learning for NSSM (Case I)")
    print("=" * 60)

    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Configuration
    n_source_systems = 150
    n_query_systems = 15
    input_dim = 1
    output_dim = 1
    latent_dim = 64
    history_len = 20
    prediction_horizon = 10

    # Generate trajectories
    print("\n[1] Generating system trajectories...")
    all_trajectories = generate_source_systems(
        n_systems=n_source_systems + n_query_systems,
        T_range=(800, 2000),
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

    # Create model (Case I: input-output data)
    print("\n[3] Creating NSSM model (Case I)...")
    model = NSSM_IO(
        input_dim=input_dim,
        output_dim=output_dim,
        latent_dim=latent_dim,
        history_len=history_len,
        encoder_hidden_dims=[128, 64, 64, 32],
        decoder_hidden_dims=[64, 64, 128],
        transition_hidden_dims=[128, 128, 128, 128],
        activation="elu",
    )
    print(f"    Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create loss function
    loss_fn = NSSMLoss_IO()

    # Create MAML trainer
    print("\n[4] Setting up MAML meta-learning...")
    maml = MAML(
        model=model,
        loss_fn=loss_fn,
        inner_lr=0.01,
        outer_lr=0.001,
        inner_steps=10,
        first_order=True,
        device=device,
    )

    # Create training tasks
    print("\n[5] Creating training tasks...")
    train_tasks = []
    for traj in source_trajs:
        task = create_task_from_trajectory(
            traj,
            context_ratio=0.4,
            history_len=history_len,
            prediction_horizon=prediction_horizon,
            batch_size=32,
        )
        train_tasks.append(task)

    # Create validation tasks
    val_tasks = []
    for traj in query_trajs[:5]:
        task = create_task_from_trajectory(
            traj,
            context_ratio=0.4,
            history_len=history_len,
            prediction_horizon=prediction_horizon,
            batch_size=32,
        )
        val_tasks.append(task)

    # Meta-training
    print("\n[6] Meta-training...")
    n_epochs = 100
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
    test_traj = query_trajs[-1]
    test_task = create_task_from_trajectory(
        test_traj,
        context_ratio=0.4,
        history_len=history_len,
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
        test_u_hist = test_task['target']['u_history'].to(device)
        test_y_hist = test_task['target']['y_history'].to(device)

        # NSSM_IO returns (final_latent, predictions_list)
        _, y_pred_list = adapted_model(
            u_history=test_u_hist,
            y_history=test_y_hist,
            prediction_horizon=prediction_horizon,
        )

        # Compute error
        y_preds = torch.stack(y_pred_list)  # (Hp, batch, output_dim)
        y_targets = torch.stack([t.to(device) for t in test_task['target']['y_targets']])

        mse = torch.mean((y_preds - y_targets.permute(1, 0, 2)) ** 2)
        print(f"    Test MSE: {mse.item():.6f}")

    # Compare with non-adapted model
    print("\n[8] Comparison: Adapted vs Non-adapted...")
    maml.model.eval()
    with torch.no_grad():
        _, y_pred_base_list = maml.model(
            u_history=test_u_hist,
            y_history=test_y_hist,
            prediction_horizon=prediction_horizon,
        )

        y_preds_base = torch.stack(y_pred_base_list)
        mse_base = torch.mean((y_preds_base - y_targets.permute(1, 0, 2)) ** 2)
        print(f"    Non-adapted MSE: {mse_base.item():.6f}")
        print(f"    Adapted MSE: {mse.item():.6f}")
        print(f"    Improvement: {((mse_base - mse) / mse_base * 100).item():.1f}%")

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
