import inspect

import torch


def load(model, path, transfer=False):
    # Old PyTorch versions lack weights_only. Use trusted checkpoints only.
    options = (
        {"weights_only": True}
        if "weights_only" in inspect.signature(torch.load).parameters
        else {}
    )
    raw = torch.load(path, map_location="cpu", **options)
    state = raw.get("model", raw.get("state_dict", raw))
    state = {
        k.split("module.", 1)[1] if k.startswith("module.") else k: v
        for k, v in state.items()
    }
    if not transfer:
        model.load_state_dict(state, strict=True)
        return
    expected = model.state_dict()
    usable = {
        k: v for k, v in state.items() if k in expected and v.shape == expected[k].shape
    }
    if not usable:
        raise ValueError("No compatible weights found")
    report = model.load_state_dict(usable, strict=False)
    print("Loaded", sorted(usable))
    print("Skipped", sorted(state.keys() - usable.keys()))
    print("New parameters", report.missing_keys)
