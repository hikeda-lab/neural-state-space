# Neural State-Space Models (NSSM)

Implementation of meta-learning for physically-constrained neural system identification based on:

> Chakrabarty et al., "Meta-Learning for Physically-Constrained Neural System Identification", Neurocomputing, 2025.

## Overview

This library provides neural state-space models (NSSMs) for black-box system identification with:

- **Meta-learning** (MAML/ANIL) for rapid adaptation to new systems
- **Physical constraints** (polytopic, curl-free) to ensure feasible predictions
- **Extended Kalman Filter** integration for state estimation

## Architecture

Two model variants are implemented:

- **NSSM_IO (Case I)**: For input-output data `{u, y}` when states are not measurable
- **NSSM_State (Case II)**: For state-input-output data `{x, u, y}` with full state access

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Case I: Input-Output Data

```python
from nssm.models.nssm import NSSM_IO
from nssm.meta_learning.maml import MAML

model = NSSM_IO(
    input_dim=1,
    output_dim=1,
    latent_dim=64,
    history_len=20,
)

maml = MAML(model, loss_fn, inner_lr=0.01, outer_lr=0.001)
maml.train(train_tasks, val_tasks, epochs=1000)
```

### Case II: State Data

```python
from nssm.models.nssm import NSSM_State
from nssm.meta_learning.maml import MAML

model = NSSM_State(
    state_dim=2,
    input_dim=1,
    output_dim=2,
    latent_dim=128,
)

maml = MAML(model, loss_fn, inner_lr=0.01, outer_lr=0.001)
```

## Examples

- `examples/van_der_pol.py`: Van der Pol oscillator (Case II)
- `examples/bouc_wen.py`: Bouc-Wen hysteretic system (Case I)

```bash
python examples/van_der_pol.py
python examples/bouc_wen.py
```

## Project Structure

```
neural-state-space/
├── nssm/
│   ├── models/
│   │   ├── encoder.py          # Encoder networks
│   │   ├── decoder.py          # Decoder networks
│   │   ├── state_transition.py # Latent dynamics
│   │   ├── constraints.py      # Physical constraints
│   │   └── nssm.py             # Complete NSSM models
│   ├── meta_learning/
│   │   ├── maml.py             # MAML implementation
│   │   └── anil.py             # ANIL variant
│   ├── estimation/
│   │   └── ekf.py              # Extended Kalman Filter
│   ├── losses.py               # Loss functions
│   └── utils.py                # Data utilities
├── examples/
│   ├── van_der_pol.py
│   └── bouc_wen.py
├── doc/
│   └── TR2025-159.pdf          # Reference paper
└── requirements.txt
```

## References

- Chakrabarty, A., Danielson, C., Berntorp, K., & Di Cairano, S. (2025). Meta-Learning for Physically-Constrained Neural System Identification. *Neurocomputing*.
- Finn, C., Abbeel, P., & Levine, S. (2017). Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks. *ICML*.

## License

MIT License
