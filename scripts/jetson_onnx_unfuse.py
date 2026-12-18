import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def main(src, dst):
    m = onnx.load(src)
    g = m.graph
    nodes = list(g.node)
    producer = {o: n for n in nodes for o in n.output}
    consumers = {}
    for n in nodes:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    groups = {}
    for sq in nodes:
        if sq.op_type != "Squeeze" or "unbind" not in sq.name:
            continue
        sl = producer[sq.input[0]]
        assert sl.op_type == "Slice"
        rs = producer[sl.input[0]]
        tr = consumers[sq.output[0]]
        assert len(tr) == 1 and tr[0].op_type == "Transpose" and list(tr[0].attribute[0].ints) == [0, 2, 1, 3], sq.name
        k = int(sq.name.rsplit("__", 1)[1])
        groups.setdefault(rs.name, []).append((k, sl, sq, tr[0]))
    drop, add_after = set(), {}
    for n_g, (rname, items) in enumerate(groups.items()):
        assert sorted(k for k, *_ in items) == [0, 1, 2], rname
        rs = next(n for n in nodes if n.name == rname)
        t5 = f"{rname}_qkv_t"
        new = [helper.make_node("Transpose", [rs.output[0]], [t5], name=f"{rname}_qkv_transpose", perm=[2, 0, 3, 1, 4])]
        for k, sl, sq, tr in sorted(items, key=lambda x: x[0]):
            ini = {}
            for nm, v in (("starts", [k]), ("ends", [k + 1]), ("axes", [0]), ("sqaxes", [0, 1])):
                ini[nm] = f"{rname}_{nm}_{k}"
                g.initializer.append(numpy_helper.from_array(np.array(v, np.int64), ini[nm]))
            sl_out = f"{rname}_sl{k}"
            new.append(helper.make_node("Slice", [t5, ini["starts"], ini["ends"], ini["axes"]], [sl_out], name=f"{rname}_slice{k}"))
            new.append(helper.make_node("Squeeze", [sl_out, ini["axes"]], [tr.output[0]], name=f"{rname}_squeeze{k}"))
            drop.update(id(x) for x in (sl, sq, tr))
        add_after[rname] = new
    out = []
    for n in nodes:
        if id(n) in drop:
            continue
        out.append(n)
        if n.name in add_after:
            out.extend(add_after[n.name])
    del g.node[:]
    g.node.extend(out)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, dst, save_as_external_data=True, all_tensors_to_one_file=True, location=Path(dst).name + ".data")
    print(f"{src}: {len(groups)} attention blocks rewritten -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
