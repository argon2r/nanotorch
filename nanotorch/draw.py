from graphviz import Digraph

def trace(root):
    #builds a set of all node and edges in a graph

    nodes = set()
    edges = set()

    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child) # recurse dfs
    build(root)
    return nodes, edges


def draw_dot(root):
    dot = Digraph(format='svg', graph_attr={'rankdir': 'LR'}) # LR = left to right
    nodes, edges = trace(root)
    for n in nodes:
        uid = str(id(n))
        dot.node(name = uid, label = "{ %s | data %.4f | grad %.4f }" % (n.label, n.data, n.grad), shape = 'record')
        if n._op:
            dot.node(name=uid + n._op, label=n._op)
            dot.edge(uid + n._op, uid)

    for n1, n2 in edges:
        dot.edge(str(id(n1)), str(id(n2)) + n2._op)

    return dot


def draw_network(mlp):
    # draws the MLP architecture (neurons as circles, layers left-to-right,
    # fully connected), as opposed to the full computation graph.

    # layer sizes: input size is how many weights each first-layer neuron has
    sizes = [len(mlp.layers[0].neurons[0].w)] + [len(layer.neurons) for layer in mlp.layers]

    dot = Digraph(format='svg', graph_attr={'rankdir': 'LR', 'size': '5,3', 'ratio': 'compress'})
    dot.attr('node', shape='circle', fixedsize='true', width='0.4', fontsize='10')

    # create the nodes, one column (layer) at a time
    layer_nodes = []
    for li, count in enumerate(sizes):
        if li == 0:
            prefix, color = 'in', '#cfe8ff'
        elif li == len(sizes) - 1:
            prefix, color = 'out', '#ffd8cf'
        else:
            prefix, color = f'h{li}', '#e8e8e8'

        nodes = []
        for ni in range(count):
            uid = f'{prefix}_{ni}'
            dot.node(uid, label='', style='filled', fillcolor=color)
            nodes.append(uid)
        layer_nodes.append(nodes)

    # fully connect consecutive layers
    for a, b in zip(layer_nodes, layer_nodes[1:]):
        for src in a:
            for dst in b:
                dot.edge(src, dst)

    return dot


# alias: draw the MLP architecture
draw_mlp = draw_network


class TrainingLog:
    # writes one row per training step to a text file:
    # step | loss | ypred0 | ypred1 | ... (one ypred column per target)

    def __init__(self, ys, path="training_log.txt"):
        self.n = len(ys)
        self.f = open(path, "w")
        header = f"{'step':>4} | {'loss':>10} | " + " | ".join(f"{'ypred' + str(i):>8}" for i in range(self.n))
        self.f.write(header + "\n")
        self.f.write("-" * len(header) + "\n")
        self.f.flush()

    def row(self, k, loss, ypred):
        line = f"{k:>4} | {loss.data:>10.6f} | " + " | ".join(f"{y.data:>8.4f}" for y in ypred)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self):
        self.f.close()