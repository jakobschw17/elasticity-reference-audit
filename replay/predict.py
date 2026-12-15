"""CPU inference for the two pinned checkpoints. See METHODS.md for sources."""

import json
import hashlib
import numpy as np
import torch
from torch.nn import functional as F


@torch.inference_mode()
def hiprl(xy, file):
    assert (
        hashlib.sha256(file.read_bytes()).hexdigest()
        == "09428b63667b4c6f469ab946cf993c941922bce2073094c125eb5d256072b7c4"
    )
    assert not torch.serialization.get_unsafe_globals_in_checkpoint(file)
    weights = torch.load(file, map_location="cpu", weights_only=True)
    assert len(weights) == 145 and all(type(t) is torch.Tensor for t in weights.values())
    assert xy.shape[1:] == (972, 2)
    result = []
    for case in torch.from_numpy(np.ascontiguousarray(xy, dtype=np.float32)):
        w = dict(weights)

        def aff(x, k):
            return F.linear(x, w.pop(k + ".weight"), w.pop(k + ".bias", None))

        def norm(x, k):
            return F.layer_norm(x, (128,), w.pop(k + ".weight"), w.pop(k + ".bias"))

        def mlp(x, k):
            return aff(F.gelu(aff(x, k + ".linear_pre.0")), k + ".linear_post")

        z = mlp(case[None], "preprocess") + w.pop("placeholder")
        for i in range(8):
            b = f"blocks.{i}."
            a = b + "Attn."
            x = aff(norm(z, b + "ln_1"), a + "in_project_x").reshape(1, 972, 8, 16).transpose(1, 2)
            q = (aff(x, a + "to_q") / w.pop(a + "temperature_q").clamp(0.01, 1)).softmax(-1)
            k = (aff(x, a + "to_k") / w.pop(a + "temperature_k").clamp(0.01, 1)).softmax(-2)
            out = q @ (k.transpose(-1, -2) @ aff(x, a + "to_v"))
            z = aff(out.transpose(1, 2).reshape_as(z), a + "to_out.0") + z
            z = mlp(norm(z, b + "ln_2"), b + "mlp") + z
        y = aff(norm(z, b + "ln_3"), b + "mlp2").view(972)
        assert not w
        result.append(y * 127.08287811279297 + 187.73873901367188)
    return torch.stack(result).numpy().astype(np.float64)


def verify(file, check):
    if hashlib.sha256(file.read_bytes()).hexdigest() != check:
        raise ValueError(f"Bad hash for {file}")


def linearno(file):
    verify(file, "0aebb1c82ef8734ca67b14fcb3b172033c4d2aa858297a594f305c18529cdc24")
    data = file.read_bytes()
    size = int.from_bytes(data[:8], "little")
    assert 0 < size < 32768
    tensors = {}
    for key, spec in json.loads(data[8 : 8 + size]).items():
        if key == "__metadata__":
            continue
        a, b = spec["data_offsets"]
        assert spec["dtype"] == "F32" and 0 <= a < b <= len(data) - size - 8
        arr = np.frombuffer(data[8 + size + a : 8 + size + b], "<f4").copy()
        tensors[key] = torch.from_numpy(arr.reshape(spec["shape"]))
    assert sum(v.numel() for v in tensors.values()) == 582275
    return tensors


def eq_forward(x, tensors):
    unused = dict(tensors)

    def aff(z, key):
        return F.linear(z, unused.pop(key + ".weight"), unused.pop(key + ".bias", None))

    def mlp(z, key):
        return aff(F.gelu(aff(z, key + ".linear_pre.0")), key + ".linear_post")

    def norm(z, key):
        return F.layer_norm(z, (128,), unused.pop(key + ".weight"), unused.pop(key + ".bias"))

    def heads(z):
        return z.reshape(*z.shape[:2], 8, 16).transpose(1, 2).contiguous()

    z = mlp(x, "preprocess") + unused.pop("placeholder")
    for layer in range(8):
        p = f"blocks.{layer}."
        a = p + "Attn."
        h = norm(z, p + "ln_1")
        q = heads(aff(h, a + "to_qk"))
        v = heads(aff(h, a + "to_v"))
        send = aff(q, a + "lin_k").softmax(-2)
        receive = aff(q, a + "lin_q").softmax(-1)
        y = receive @ (send.transpose(-1, -2) @ v)
        y = y.transpose(1, 2).reshape_as(z)
        z = z + y
        z = z + mlp(norm(z, p + "ln_2"), p + "mlp")
    raw = aff(norm(z, p + "ln_3"), p + "mlp2")
    assert not unused
    l, m, n = raw.unbind(-1)
    return torch.sqrt((l * l - l * m + m * m + 3 * n * n).clamp_min(0) + 1e-12) * 187.73873901367188


@torch.inference_mode()
def efradeca(xy, file):
    weights = linearno(file)
    x = torch.from_numpy(np.ascontiguousarray(xy, dtype=np.float32))
    y = torch.cat([eq_forward(a[None], weights) for a in x])
    return y.numpy().astype(np.float64)
