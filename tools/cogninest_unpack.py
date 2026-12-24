"""
Безопасная распаковка сохранённых сетей cogninest (Carriere et al. 2026, https://doi.org/10.1007/s11571-026-10415-5;
код ~/.brain/cogninest_src) в npz: pickle читается ограниченным загрузчиком — разрешены только конструкторы
pandas/numpy, перечисленные ниже (список получен pickletools без выполнения кода), прочее — ошибка.

    OMP_NUM_THREADS=1 .venv/bin/python -I tools/cogninest_unpack.py <network_N> <out.npz>
"""

import pickle
import sys

import numpy as np

ALLOWED = {
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pandas._libs.internals", "_unpickle_block"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("builtins", "slice"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
    ("numpy._core.numeric", "_frombuffer"),
    ("numpy.core.numeric", "_frombuffer"),
}


class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"запрещено: {module}.{name}")
        return super().find_class(module, name)


def main(src: str, dst: str) -> None:
    with open(src, "rb") as f:
        d = Safe(f).load()
    out = {}
    ex = d["excitatory_neurons"]
    print("exc столбцы:", list(ex.columns))
    areas = list(dict.fromkeys(ex["area"].tolist()))
    out["areas"] = np.array(areas)
    out["exc_id"] = ex["global_id"].to_numpy(np.int64)
    out["exc_area"] = np.array([areas.index(a) for a in ex["area"]], np.int64)
    for col in ("V_m", "om", "om_e"):
        if col in ex.columns:
            out[f"exc_{col}"] = ex[col].to_numpy(np.float64)
    for key in ("inhibitory_neurons", "global_inhibition"):
        t = d[key]
        out[f"{key}_id"] = t["global_id"].to_numpy(np.int64)
        out[f"{key}_area"] = np.array([areas.index(a) for a in t["area"]], np.int64)
        if "V_m" in t.columns:
            out[f"{key}_V_m"] = t["V_m"].to_numpy(np.float64)
    w = d["weight"]
    print("веса столбцы:", list(w.columns), len(w))
    print("модели синапсов:", w["synapse_model"].value_counts().to_dict())
    print("рецепторы:", w["receptor"].value_counts().to_dict())
    for col in ("source", "target", "receptor", "delay", "weight"):
        out[f"w_{col}"] = w[col].to_numpy()
    out["w_model"] = np.array([str(x) for x in w["synapse_model"]])
    for k in ("pattern_motor", "pattern_visual", "pattern_auditory", "pattern_articulatory"):
        out[k] = np.array(d[k], np.int64)
    for k in ("param_excitatory", "param_inhibitory", "param_global"):
        print(k, d[k].to_dict("records"))
    np.savez_compressed(dst, **out)
    print("сохранено", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
