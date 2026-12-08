# Hardware setup for training and prediction

This package helps a training or prediction command choose whether a model runs
on the CPU or a GPU. It also prepares the input arrays on the selected hardware.
The training loop that adjusts the model's weights is currently in the
[heat training command](../../../../heat_equation/src/python/heat_example/workflows/train.py).

| File or directory | What it does |
| --- | --- |
| [__init__.py](__init__.py) | Identifies the surrogate_training package. |
| [device.py](device.py) | resolve_device validates a CPU/GPU selection; graph_to_device moves every input array to that processor. |

To see how the helper interprets a hardware setting, run this after installing
the common package:

```bash
python3 - <<'PY'
from surrogate_training.device import resolve_device

device = resolve_device("cpu")
print(device)
PY
```

It prints `cpu`. The returned object tells PyTorch where to store arrays and
perform calculations. In a GPU allocation, use `resolve_device("cuda:0")` to
select the first visible GPU; an unavailable GPU is rejected. User commands
expose this choice as `--device`; see the [CPU/GPU command
examples](../../../docs/surrogate_training.md#choose-cpu-or-gpu).
