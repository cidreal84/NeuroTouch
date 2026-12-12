OH 😭 You mean the entire finished README, with all the #, ##, ### headings visible in the copyable Markdown, not just the heading outline.

Yes! The full version should be inside one Markdown code block, including the image paths:

# NeuroTouch
### Biologically Grounded Computational Neuroscience
**Building neural simulations from individual neurons to interconnected networks.**
NeuroTouch is a computational neuroscience project focused on exploring how biologically grounded neural models behave, communicate, and process sensory-like signals.
Built from the cellular level upward, the project begins with mathematical models of individual neurons before extending into synaptic communication and multi-neuron networks.
Its long-term research direction is to investigate how simulated neural systems respond to and process touch-inspired sensory input.
---
## Research Overview
NeuroTouch follows a bottom-up approach to computational neuroscience, progressively building from individual cellular dynamics toward interconnected neural systems.
![Single Hodgkin-Huxley action potential](docs/images/action_potential.png)
### Research Progression
1. **Cellular dynamics** — Understanding how individual neurons generate electrical activity.
2. **Synaptic communication** — Modeling how neurons influence one another.
3. **Network dynamics** — Investigating the collective behavior of interconnected neurons.
4. **Sensory processing** — Exploring how neural networks respond to structured, touch-inspired signals.
Each stage builds upon the mathematical and computational foundations established by the previous one.
---
## Project Milestones
### Milestone 1 — Neuron Laboratory
**Single-Neuron Modeling**
Development of a single-compartment Hodgkin–Huxley neuron model.
Implemented components:
- Two independent numerical integration methods.
- Action potential simulation and analysis.
- Voltage, ionic current, and gating-variable visualization.
- Automated validation test suite.
- Interactive PySide6 graphical interface.
![Gating variables during the spike](docs/images/gating_variables.png)
### Milestone 2 — Synaptic Communication
**Two-Neuron Modeling**
Introduction of communication between two Hodgkin–Huxley neurons.
Implemented components:
- Two independently modeled neurons.
- Directed synaptic connections.
- Spike-triggered synaptic activation.
- Exponential synaptic conductance dynamics.
This milestone establishes the foundation for studying interactions between individual neurons.
### Milestone 3 — Neural Networks
**Multi-Neuron Modeling**
Extension from a two-neuron system to multi-neuron networks.
Implemented components:
- Multiple interconnected neurons.
- Directed synaptic connections.
- Summation of synaptic currents at individual neurons.
- Initial network-level simulation capabilities.
The objective is to establish a scalable foundation for investigating collective neural behavior.
![Directed two-neuron network](docs/images/network_schematic.png)
---
## Scientific Foundations
NeuroTouch currently uses the Hodgkin–Huxley framework to represent neuronal electrical dynamics.
The model describes changes in membrane potential through voltage-dependent ionic conductances and membrane currents.
All simulations are based on explicitly defined mathematical equations and documented assumptions.
**Scientific limitations**
A single-compartment Hodgkin–Huxley neuron is a simplified mathematical model. It does not represent a complete brain, biological touch receptor, or fully developed sensory-processing system.
For detailed mathematical assumptions and model limitations, see:
- [`docs/architecture.md`](docs/architecture.md)
- [`docs/equations.md`](docs/equations.md)
---
## Technology & Architecture
| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| Numerical simulation | NumPy / SciPy |
| Graphical interface | PySide6 |
| Visualization | Matplotlib |
| Testing | Pytest |
### Project Structure
```text
NeuroTouch/
├── src/
│   ├── biology/        # Parameters, units and gating kinetics
│   ├── neurons/        # Neuron models and ODE definitions
│   ├── simulation/     # Integrators, stimuli and network simulation
│   ├── interface/      # GUI-independent application logic
│   └── visualization/  # Scientific plotting
│
├── gui/                # PySide6 application
├── tests/              # Automated validation
├── experiments/        # Reproducible simulation experiments
├── docs/               # Scientific documentation
│   └── images/         # Documentation figures
│
├── pyproject.toml
└── README.md

Architectural principle: Biological parameters, mathematical neuron models, numerical integration, application logic, and visualization remain separated to support maintainability and future development.

Installation

Requirements

* Python 3.11 or newer
* macOS, Linux, or Windows
* Git

Environment Setup

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

Running Validation

pytest

Running Experiments

python experiments/01_hh_action_potential.py
python experiments/02_current_frequency.py
python experiments/03_coupled_neurons.py
python experiments/04_synaptic_delay.py
python experiments/05_multineuron_network.py
python experiments/06_network_dynamics.py

Experiment outputs are written to experiments/output/.

Launching the Neuron Laboratory

pip install -e ".[gui]"
python -m gui

Alternatively:

neurotouch-lab

Neuron Laboratory Interface

The interactive laboratory provides controls for configuring and observing single-neuron simulations.

Simulation Controls

* Applied current
* Sodium conductance (g_Na)
* Potassium conductance (g_K)
* Leak conductance (g_L)
* Membrane capacitance (C_m)
* Initial membrane voltage
* Simulation duration
* RK4 integration time step

Available Actions

* Run
* Stop
* Reset
* Restore defaults
* Export CSV

Visualizations

* Membrane potential over time: V(t)
* Ionic currents
* Gating variables: m, h, n

Parameter definitions and interface constraints are documented in docs/interface.md⁠￼.

Units & Conventions

NeuroTouch uses consistent scientific units throughout its simulations.

Quantity	Unit
Time	ms
Voltage	mV
Membrane capacitance	µF/cm²
Conductance	mS/cm²
Current density	µA/cm²
Temperature	°C

Documentation & Validation

Scientific assumptions, implementation details, and validation results are maintained separately from the source code.

Document	Description
docs/architecture.md	Software architecture
docs/equations.md	Mathematical equations and model assumptions
docs/interface.md	GUI controls and parameter constraints
docs/validation.md	Validation results and implementation status

Documentation figures are generated using docs/make_images.py from the classical Hodgkin–Huxley (1952) equations.

These figures serve as scientific illustrations and are not presented as experimental outputs from the research implementation.

Development Status

NeuroTouch is under active development.

Implemented capabilities and planned research milestones are tracked separately in docs/validation.md.

Development prioritizes:

* Mathematical correctness.
* Reproducibility.
* Modular architecture.
* Scientific transparency.
* Clearly documented model limitations.

License

Copyright © 2026 Kevin. All rights reserved.

NeuroTouch is source-available under a custom limited-use license.

The source code may be viewed, executed, and modified for personal, educational, and non-commercial research purposes.

Commercial use, redistribution, and distribution of modified versions require prior written permission from the copyright holder.

See LICENSE for the complete terms.





