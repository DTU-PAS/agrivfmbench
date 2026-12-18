import sys

import onnx


def fp32_layers(path):
    m = onnx.load(path, load_external_data=False)
    prod = {o: n for n in m.graph.node for o in n.output}
    names = []
    for sm in m.graph.node:
        if sm.op_type == "Softmax" and prod[sm.input[0]].op_type == "MatMul":
            mm = prod[sm.input[0]]
            names += [prod[i].name for i in mm.input if i in prod and prod[i].op_type == "Mul"] + [mm.name, sm.name]
    return ",".join(f"{n}:fp32" for n in names)


if __name__ == "__main__":
    print(fp32_layers(sys.argv[1]))
