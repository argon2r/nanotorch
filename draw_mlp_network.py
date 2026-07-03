from nanotorch.nn import MLP
from nanotorch.draw import draw_network

# same architecture as test_mlp.py: 3 inputs -> 4 -> 4 -> 1
n = MLP(3, [4, 4, 1])

dot = draw_network(n)
dot.render("mlp_network", view=True)
print("wrote mlp_network.svg")
