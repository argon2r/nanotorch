from nanotorch.engine import Value
from nanotorch.nn import MLP
from nanotorch.draw import draw_dot
from nanotorch.draw import draw_mlp, draw_dot, TrainingLog

xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
]

n = MLP(3, [4, 4, 1])

ys = [1.0, -1.0, -1.0, 1.0] #desired targets

# ygt = y ground truth
# yout = y output

log = TrainingLog(ys)  # writes training_log.txt 

for k in range(20):
    
    ypred = [n(x) for x in xs]
    loss = sum(((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred)), Value(0))

    # backward pass
    for p in n.parameters():
        p.grad = 0.0  # reset the gradients to 0

    loss.backward()
    # update
    for p in n.parameters():
        p.data += -0.05 * p.grad

    log.row(k, loss, ypred)

log.close()

ypred = [n(x) for x in xs]
loss = sum(((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred)), Value(0))
print("final loss:", loss.data)
print("predictions:", [y.data for y in ypred])

# visualize the computation graph for the first prediction
# (swap ypred[0] for `loss` to see the full graph over all samples)
dot = draw_dot(loss)
dot.render("mlp_graph", view=True)