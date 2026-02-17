"""
Utility functions for Neural State-Space Models.

Includes data preprocessing, task creation for meta-learning, and visualization.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class SystemTrajectory:
    """
    Container for system trajectory data.

    Stores state, input, and output sequences from a single system.
    """

    def __init__(
        self,
        states: Optional[torch.Tensor] = None,
        inputs: Optional[torch.Tensor] = None,
        outputs: Optional[torch.Tensor] = None,
        system_id: Optional[int] = None,
    ):
        """
        Args:
            states: State trajectory (T, state_dim) or None for I/O case
            inputs: Input trajectory (T, input_dim)
            outputs: Output trajectory (T, output_dim)
            system_id: Identifier for the source system
        """
        self.states = states
        self.inputs = inputs
        self.outputs = outputs
        self.system_id = system_id

        # Determine trajectory length
        if outputs is not None:
            self.length = outputs.shape[0]
        elif inputs is not None:
            self.length = inputs.shape[0]
        elif states is not None:
            self.length = states.shape[0]
        else:
            self.length = 0

    def to(self, device: str) -> "SystemTrajectory":
        """Move trajectory to device."""
        return SystemTrajectory(
            states=self.states.to(device) if self.states is not None else None,
            inputs=self.inputs.to(device) if self.inputs is not None else None,
            outputs=self.outputs.to(device) if self.outputs is not None else None,
            system_id=self.system_id,
        )

    def __len__(self) -> int:
        return self.length


class MetaDataset(Dataset):
    """
    Dataset for meta-learning with NSSM.

    Organizes trajectories into tasks with context/target splits.
    """

    def __init__(
        self,
        trajectories: List[SystemTrajectory],
        context_ratio: float = 0.2,
        history_len: int = 10,
        prediction_horizon: int = 5,
        case: str = "state",
    ):
        """
        Args:
            trajectories: List of system trajectories
            context_ratio: Fraction of trajectory for context (adaptation)
            history_len: Window length for I/O case
            prediction_horizon: Number of steps to predict
            case: 'state' for Case II, 'io' for Case I
        """
        self.trajectories = trajectories
        self.context_ratio = context_ratio
        self.history_len = history_len
        self.prediction_horizon = prediction_horizon
        self.case = case.lower()

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, idx: int) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Get a task (context and target data) for a trajectory.

        Returns:
            Dictionary with 'context' and 'target' data
        """
        traj = self.trajectories[idx]

        # Split into context and target
        context_len = int(traj.length * self.context_ratio)
        target_start = context_len

        if self.case == "state":
            return self._create_state_task(traj, context_len, target_start)
        else:
            return self._create_io_task(traj, context_len, target_start)

    def _create_state_task(
        self,
        traj: SystemTrajectory,
        context_len: int,
        target_start: int,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """Create task for Case II (state data)."""
        # Context data (for adaptation)
        context_x = traj.states[:context_len - self.prediction_horizon]
        context_u = traj.inputs[:context_len - self.prediction_horizon]

        # Context targets
        context_x_targets = [
            traj.states[i+1:i+1+self.prediction_horizon]
            for i in range(len(context_x))
        ]
        context_y_targets = [
            traj.outputs[i+1:i+1+self.prediction_horizon]
            for i in range(len(context_x))
        ]

        # Target data (for evaluation)
        target_x = traj.states[target_start:-self.prediction_horizon]
        target_u = traj.inputs[target_start:-self.prediction_horizon]

        # Target targets
        target_x_targets = [
            traj.states[target_start+i+1:target_start+i+1+self.prediction_horizon]
            for i in range(len(target_x))
        ]
        target_y_targets = [
            traj.outputs[target_start+i+1:target_start+i+1+self.prediction_horizon]
            for i in range(len(target_x))
        ]

        # Sample a single batch from each
        ctx_idx = torch.randint(0, len(context_x), (min(32, len(context_x)),))
        tgt_idx = torch.randint(0, len(target_x), (min(32, len(target_x)),))

        return {
            'context': {
                'x': context_x[ctx_idx],
                'u': context_u[ctx_idx],
                'x_targets': [context_x_targets[i] for i in ctx_idx],
                'y_targets': [context_y_targets[i] for i in ctx_idx],
                'horizon': self.prediction_horizon,
            },
            'target': {
                'x': target_x[tgt_idx],
                'u': target_u[tgt_idx],
                'x_targets': [target_x_targets[i] for i in tgt_idx],
                'y_targets': [target_y_targets[i] for i in tgt_idx],
                'horizon': self.prediction_horizon,
            },
        }

    def _create_io_task(
        self,
        traj: SystemTrajectory,
        context_len: int,
        target_start: int,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """Create task for Case I (I/O data)."""
        H = self.history_len
        Hp = self.prediction_horizon

        # Context data
        context_samples = []
        for t in range(H, context_len - Hp):
            context_samples.append({
                'u_history': traj.inputs[t-H:t],
                'y_history': traj.outputs[t-H:t],
                'y_targets': traj.outputs[t:t+Hp],
            })

        # Target data
        target_samples = []
        for t in range(target_start + H, traj.length - Hp):
            target_samples.append({
                'u_history': traj.inputs[t-H:t],
                'y_history': traj.outputs[t-H:t],
                'y_targets': traj.outputs[t:t+Hp],
            })

        # Sample batches
        ctx_idx = torch.randint(0, len(context_samples), (min(32, len(context_samples)),))
        tgt_idx = torch.randint(0, len(target_samples), (min(32, len(target_samples)),))

        return {
            'context': {
                'u_history': torch.stack([context_samples[i]['u_history'] for i in ctx_idx]),
                'y_history': torch.stack([context_samples[i]['y_history'] for i in ctx_idx]),
                'y_targets': [context_samples[i]['y_targets'] for i in ctx_idx],
                'horizon': Hp,
            },
            'target': {
                'u_history': torch.stack([target_samples[i]['u_history'] for i in tgt_idx]),
                'y_history': torch.stack([target_samples[i]['y_history'] for i in tgt_idx]),
                'y_targets': [target_samples[i]['y_targets'] for i in tgt_idx],
                'horizon': Hp,
            },
        }


def create_meta_tasks(
    trajectories: List[SystemTrajectory],
    context_ratio: float = 0.2,
    history_len: int = 10,
    prediction_horizon: int = 5,
    case: str = "state",
    batch_size: int = 32,
) -> List[Dict[str, Dict[str, torch.Tensor]]]:
    """
    Create meta-learning tasks from trajectories.

    Args:
        trajectories: List of system trajectories
        context_ratio: Fraction for context data
        history_len: Window length for I/O case
        prediction_horizon: Steps to predict
        case: 'state' or 'io'
        batch_size: Samples per task

    Returns:
        List of tasks
    """
    dataset = MetaDataset(
        trajectories=trajectories,
        context_ratio=context_ratio,
        history_len=history_len,
        prediction_horizon=prediction_horizon,
        case=case,
    )

    tasks = [dataset[i] for i in range(len(dataset))]
    return tasks


def split_source_query(
    trajectories: List[SystemTrajectory],
    query_ratio: float = 0.2,
    seed: Optional[int] = None,
) -> Tuple[List[SystemTrajectory], List[SystemTrajectory]]:
    """
    Split trajectories into source and query sets.

    Args:
        trajectories: All trajectories
        query_ratio: Fraction for query systems
        seed: Random seed

    Returns:
        Tuple of (source_trajectories, query_trajectories)
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    n_total = len(trajectories)
    n_query = int(n_total * query_ratio)

    indices = torch.randperm(n_total)
    query_indices = indices[:n_query]
    source_indices = indices[n_query:]

    source_trajs = [trajectories[i] for i in source_indices]
    query_trajs = [trajectories[i] for i in query_indices]

    return source_trajs, query_trajs


def normalize_data(
    trajectories: List[SystemTrajectory],
    stats: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[List[SystemTrajectory], Dict[str, torch.Tensor]]:
    """
    Normalize trajectory data to zero mean and unit variance.

    Args:
        trajectories: List of trajectories
        stats: Pre-computed statistics (for test data)

    Returns:
        Tuple of (normalized trajectories, statistics)
    """
    if stats is None:
        # Compute statistics from data
        all_states = []
        all_inputs = []
        all_outputs = []

        for traj in trajectories:
            if traj.states is not None:
                all_states.append(traj.states)
            if traj.inputs is not None:
                all_inputs.append(traj.inputs)
            if traj.outputs is not None:
                all_outputs.append(traj.outputs)

        stats = {}

        if all_states:
            states = torch.cat(all_states, dim=0)
            stats['state_mean'] = states.mean(dim=0)
            stats['state_std'] = states.std(dim=0) + 1e-8

        if all_inputs:
            inputs = torch.cat(all_inputs, dim=0)
            stats['input_mean'] = inputs.mean(dim=0)
            stats['input_std'] = inputs.std(dim=0) + 1e-8

        if all_outputs:
            outputs = torch.cat(all_outputs, dim=0)
            stats['output_mean'] = outputs.mean(dim=0)
            stats['output_std'] = outputs.std(dim=0) + 1e-8

    # Normalize trajectories
    normalized_trajs = []
    for traj in trajectories:
        norm_traj = SystemTrajectory(
            states=(
                (traj.states - stats['state_mean']) / stats['state_std']
                if traj.states is not None and 'state_mean' in stats
                else traj.states
            ),
            inputs=(
                (traj.inputs - stats['input_mean']) / stats['input_std']
                if traj.inputs is not None and 'input_mean' in stats
                else traj.inputs
            ),
            outputs=(
                (traj.outputs - stats['output_mean']) / stats['output_std']
                if traj.outputs is not None and 'output_mean' in stats
                else traj.outputs
            ),
            system_id=traj.system_id,
        )
        normalized_trajs.append(norm_traj)

    return normalized_trajs, stats


def denormalize_output(
    y_normalized: torch.Tensor,
    stats: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Denormalize output predictions."""
    return y_normalized * stats['output_std'] + stats['output_mean']


def create_sliding_windows(
    trajectory: SystemTrajectory,
    history_len: int,
    prediction_horizon: int,
) -> Dict[str, torch.Tensor]:
    """
    Create sliding window samples from a trajectory.

    Args:
        trajectory: System trajectory
        history_len: Length of history window
        prediction_horizon: Steps to predict

    Returns:
        Dictionary with windowed data
    """
    T = trajectory.length
    H = history_len
    Hp = prediction_horizon

    samples = {
        'u_history': [],
        'y_history': [],
        'y_targets': [],
    }

    if trajectory.states is not None:
        samples['x'] = []
        samples['x_targets'] = []

    for t in range(H, T - Hp):
        samples['u_history'].append(trajectory.inputs[t-H:t])
        samples['y_history'].append(trajectory.outputs[t-H:t])
        samples['y_targets'].append(trajectory.outputs[t:t+Hp])

        if trajectory.states is not None:
            samples['x'].append(trajectory.states[t])
            samples['x_targets'].append(trajectory.states[t:t+Hp])

    # Stack into tensors
    for key in samples:
        if samples[key]:
            samples[key] = torch.stack(samples[key])

    return samples
