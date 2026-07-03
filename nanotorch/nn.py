import random
from nanotorch.engine import Value

class Neuron:

    def __init__(self, nin):
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin) ]
        self.b = Value(random.uniform(-1,1))

    def __call__(self, x):
        # w * x + b for _ in range nin
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b )
        out = act.tanh()
        return out

    def parameters(self):
        return self.w + [self.b]


class Layer:

    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]
        # params = []
        # for neuron in self.neurons:
        #   ps = neuron.parameters()
        #   params.extend(ps)
        # return params


class MLP:

    def __init__(self, nin, nouts): # here nouts is a list (list of all the neurons in all the layers)
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        # If the final output is a list with one element, return the element itself.
        # This is typical for single-output networks where you want the scalar output.
        if isinstance(x, list) and len(x) == 1:
            return x[0]
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

