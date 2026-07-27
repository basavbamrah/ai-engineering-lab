# Micrograd: Scalar-Valued Autograd Engine

## Project Overview
A lightweight, from-scratch implementation of a scalar-valued automatic differentiation engine and neural network library inspired by Andrej Karpathy's *Micrograd*. Built as part of **Phase 1: Core AI Foundations** of the AI Engineering Curriculum.

## Features
- **Autograd Engine (`src/engine.py`)**: Supports reverse-mode autograd over dynamically built computation graphs.
- **Neural Network Library (`src/nn.py`)**: Implements `Neuron`, `Layer`, and `MLP` primitives.
- **Verification (`tests/`)**: Automated unit tests cross-checking analytical gradients against PyTorch and finite-difference numerical checks.
- **Benchmarking (`benchmarks/`)**: Micro-benchmarks measuring forward and backward execution latency.

## Project Structure
```text
micrograd/
├── src/
│   ├── engine.py
│   └── nn.py
├── tests/
│   └── test_engine.py
├── benchmarks/
│   └── bench_engine.py
├── docs/
│   └── architecture.md
├── micrograd.py
└── README.md
```

## Running Tests & Benchmarks
```bash
pytest tests/
python benchmarks/bench_engine.py
```
