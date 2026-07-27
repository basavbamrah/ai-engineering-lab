# AI Engineering Lab

> **A First-Principles AI Engineering & Deep Learning Systems Lab**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## 🎯 Purpose & Mission

This repository serves as a hands-on AI engineering workspace focused on understanding deep learning, autograd engines, neural architectures, and optimization systems from the ground up.

Rather than relying on high-level APIs as black boxes, every project in this lab is built from core mathematical principles, validated against framework reference implementations, benchmarked for efficiency, and documented with production-grade engineering standards.

### Core Engineering Principles
1. **Build Before Using**: Implement algorithms and computational graphs from scratch before wrapping them in production libraries.
2. **Benchmark Everything**: Validate all implementations with empirical latency, memory usage, and numerical precision checks.
3. **Software Quality**: Maintain clean modular code, comprehensive unit tests, and clear architectural design docs.

---

## 🚀 Active Focus: Micrograd Engine

The repository is currently focused on **Phase 01: Foundations**, implementing **Micrograd**—a scalar-valued automatic differentiation engine and neural network library.

👉 **[Explore the Micrograd Documentation & Implementation](01_foundations/micrograd/README.md)**

### Key Modules under Development:
- **Scalar Autograd Engine** (`01_foundations/micrograd/src/engine.py`): Dynamic computational graph building with reverse-mode automatic differentiation.
- **Neural Network Primitives** (`01_foundations/micrograd/src/nn.py`): `Neuron`, `Layer`, and `MLP` building blocks.
- **Verification Suite** (`01_foundations/micrograd/tests/test_engine.py`): Analytical gradient verification cross-checked against PyTorch `torch.Tensor`.
- **Benchmarking Suite** (`01_foundations/micrograd/benchmarks/bench_engine.py`): Latency and memory profiling.

---

## 🏗️ Repository Structure

```text
ai-engineering-lab/
├── 01_foundations/
│   └── micrograd/          <-- 🟢 Active Focus: Autograd Engine & MLP Library
│       ├── src/            # Core engine & neural net modules
│       ├── tests/          # PyTorch cross-validation unit tests
│       ├── benchmarks/     # Latency & memory benchmarking
│       ├── docs/           # Architecture notes & DAG diagrams
│       ├── micrograd.py    # Playground / experiment runner
│       └── README.md       # Micrograd Detailed README
├── md/                     # Curriculum & engineering standards guides
├── requirements.txt        # Shared dependencies
├── LICENSE                 # MIT License
└── README.md               # Master Lab Overview (This File)
```

---

## 🧪 Quickstart & Verification

```bash
# Clone the repository
git clone git@github.com:basavbamrah/ai-engineering-lab.git
cd ai-engineering-lab

# Activate environment & install requirements
conda activate dl
pip install -r requirements.txt

# Run Micrograd unit tests
pytest 01_foundations/micrograd/tests/

# Run Micrograd benchmarks
python 01_foundations/micrograd/benchmarks/bench_engine.py
```

---

## 📄 License
Distributed under the MIT License. See [LICENSE](LICENSE) for details.
