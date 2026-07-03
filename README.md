# nanotorch

A tiny scalar-valued autograd engine with a small neural-network library built on top of it. Built while following Andrej Karpathy's micrograd.

Each `Value` node tracks its data and gradient and remembers how it was produced, so calling `.backward()` runs reverse-mode automatic differentiation over the whole expression graph. On top of that sits a minimal MLP (multi-layer perceptron) with `tanh` neurons.

`nanotorch` operates on individual scalars rather than tensors. It is meant as a learning tool to show how backpropagation and neural-network training actually work under the hood the same core idea that libraries like PyTorch implement at scale. What you get: a `Value` autograd core, composable `Neuron` / `Layer` / `MLP` building blocks, gradient-descent training, and Graphviz helpers to visualize both the computation graph and the network architecture.


## Visualization

Two helpers in `nanotorch.draw` render SVGs via Graphviz:

- `draw_dot(value)` — the full **computation graph** (every add / mul / tanh op).
- `draw_network(mlp)` — the **network architecture** (neurons as circles, layers
  left-to-right, fully connected).

```python
from nanotorch import MLP, draw_network

n = MLP(3, [4, 4, 1])
dot = draw_network(n)
dot.render("mlp_network", view=True)   # writes mlp_network.svg
```

## Examples

- `test_neuron1.py`, `test_neuron2.py` — single-neuron forward/backward passes with graph visualization.
- `test_mlp.py` — trains the MLP above and renders its computation graph.
- `draw_mlp_network.py` — renders the MLP architecture diagram.

Run any of them directly, e.g.:

```bash
python test_mlp.py
```

## Project layout

```
nanotorch/
  engine.py   # Value: the autograd core
  nn.py       # Neuron, Layer, MLP
  draw.py     # draw_dot, draw_network (Graphviz visualization)
```
