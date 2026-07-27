# Micrograd Architecture & Design

## Overview
Micrograd is a scalar-valued automatic differentiation engine. It builds a Directed Acyclic Graph (DAG) of scalar operations during the forward pass and executes reverse-mode automatic differentiation (backpropagation) during the backward pass.

## Core Data Structures

### `Value`
- `data`: Floating-point scalar value ($x$)
- `grad`: Accumulating gradient ($\frac{\partial L}{\partial x}$)
- `_backward()`: Closure computing local gradients using the chain rule
- `_prev`: Set of child `Value` nodes in the computational graph

```mermaid
graph TD
    A["Value a (data, grad)"] --> C["Operation (+)"]
    B["Value b (data, grad)"] --> C
    C --> D["Value c (data, grad)"]
```
