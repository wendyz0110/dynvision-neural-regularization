"""
CordsNet-R8 models (from common/cordsnet_model.py and common/cordsnet_things.py, unchanged).

build_cordsnet: DynVision's CordsNet with the CordsNet authors' pretrained checkpoint
(cordsnetr8.pth). DynVision's built-in loader downloads the file to a hard-coded path, so here we
subclass CordsNet and hand it the state dict from a local file; the name translation and loading
are still done by DynVision, and every checkpoint tensor is verified afterwards.

build_cordsnet_things: the same model with two parallel classification heads.

The backbone and the ImageNet head come from the CordsNet authors' checkpoint (cordsnetr8.pth,
loaded by build_cordsnet with every tensor verified). The THINGS head is a trained
Linear(512, 1854) on the same 512-d classifier input (layer7 + layer8 -> global average pool),
stored in one self-contained file (see "THINGS head file" below).

DynVision's forward calls the classifier once per time step and returns one tensor, so both heads
live in one weight_norm(Linear(512, 1000 + 1854)): outputs 0-999 are the ImageNet head (unchanged),
outputs 1000-2853 the THINGS head (THINGS class k = output 1000 + k). Each output depends only on
its own weight row, and weight_norm works per row, so this is exactly two separate heads; take each
head's slice of the logits (heads.imagenet, heads.things) and apply its own softmax / CE. Only the
last layer is replaced, so everything else in DynVision (time steps, idle period, response
recording) works as for the original model.

Usage:
    from neuralign.model import build_cordsnet_things
    model, heads, info = build_cordsnet_things("cordsnetr8.pth", "things_head_1854.pt", trainable=True)
    logits = model(x)                               # x: (B, T, 3, 224, 224) -> logits (B, T, 2854)
    imagenet_logits = logits[..., heads.imagenet]   # (B, T, 1000), CordsNet's ImageNet class order
    things_logits = logits[..., heads.things]       # (B, T, 1854), class order = heads.things_classes
    y = heads.labels(concept_names)                 # THINGS concept names (uniqueID) -> class indices

THINGS head file (a dict saved with torch.save; loads with weights_only=True):
    format              "cordsnet_things_head_v1"
    state_dict          weight-norm Linear(512, 1854): parametrizations.weight.original0 (g, 1854 x 1),
                        parametrizations.weight.original1 (v, 1854 x 512), bias (1854)
    classes             1854 THINGS concept names (uniqueID), index = THINGS class
    is_overlap          1854 bools: concept matched to ImageNet classes
    imagenet_classes    1854 lists: the matched ImageNet class indices (empty if no overlap)
    description, training   how the head was made and its validation results
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from dynvision.models import CordsNet

# Dynamics settings matching the original paper / repo:
# tau = 10 ms, dt = 2 ms (alpha = dt / tau = 0.2), 100 idle steps (200 ms) of
# spontaneous activity, then 100 steps (200 ms) of stimulus presentation.
DEFAULT_MODEL_KWARGS = dict(
    n_timesteps=100,
    idle_timesteps=100,
    dt=2.0,
    tau=10.0,
    t_feedforward=2.0,
    t_recurrence=2.0,
    t_skip=2.0,
)


def _translate_key(key, translation):
    """Map an original-repo parameter name to DynVision's name (same rule as DynVision)."""
    for old, new in translation.items():
        if old in key:
            return key.replace(old, new)
    return key


def verify_pretrained_loaded(model, checkpoint_state_dict):
    """Check that every checkpoint tensor ended up in the model unchanged.

    DynVision loads with strict=False, so a renamed or missing layer would be
    silently left at its random initialization. Raise instead.
    """
    translation = model.translate_pretrained_layer_names()
    model_sd = model.state_dict()
    problems = []
    for key, value in checkpoint_state_dict.items():
        new_key = _translate_key(key, translation)
        if new_key not in model_sd:
            problems.append(f"missing in model: {key} -> {new_key}")
        elif model_sd[new_key].shape != value.shape:
            problems.append(f"shape mismatch: {key} {tuple(value.shape)} vs {tuple(model_sd[new_key].shape)}")
        elif not torch.equal(model_sd[new_key].detach().cpu(), value.cpu()):
            problems.append(f"value mismatch: {key} -> {new_key}")
    if problems:
        raise RuntimeError(
            "Pretrained CordsNet weights were not loaded correctly:\n  " + "\n  ".join(problems)
        )
    return len(checkpoint_state_dict)


def build_cordsnet(checkpoint_path, trainable=False, n_classes=1000, image_size=224, **model_kwargs):
    """Build DynVision's CordsNet initialized from a local CordsNet checkpoint.

    Args:
        checkpoint_path: path to the original repo's `cordsnetr8.pth`.
        trainable: False -> all parameters frozen (target / inference).
                   True  -> all parameters trainable except the fixed time
                   constants (student). Note DynVision's own default with a
                   pretrained init is to train only the classifier; we override it.
        n_classes: number of output classes (1000 = keep the ImageNet readout).
        image_size: input height/width (CordsNet's spatial biases require 224).
        **model_kwargs: overrides for DEFAULT_MODEL_KWARGS.

    Returns:
        (model, info) where info records the settings used.
    """
    checkpoint_path = Path(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    kwargs = {**DEFAULT_MODEL_KWARGS, **model_kwargs}

    def _load_local(self):
        # DynVision may modify the dict it receives, so give it a copy.
        return {k: v.clone() for k, v in ckpt.items()}

    LocalCordsNet = type("LocalCordsNet", (CordsNet,), {"download_pretrained_state_dict": _load_local})
    model = LocalCordsNet(
        input_dims=(kwargs["n_timesteps"], 3, image_size, image_size),
        n_classes=n_classes,
        init_with_pretrained=True,
        **kwargs,
    )

    n_checked = verify_pretrained_loaded(model, ckpt)

    if trainable:
        # requires_grad is left as constructed (time constants stay fixed);
        # make DynVision treat every parameter as trainable.
        model.trainable_parameter_names = list(model.state_dict().keys())
    else:
        for p in model.parameters():
            p.requires_grad = False
        model.trainable_parameter_names = []
        model.eval()

    info = {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_tensors_verified": n_checked,
        "trainable": trainable,
        "n_classes": n_classes,
        "image_size": image_size,
        "model_kwargs": kwargs,
    }
    return model, info


def repeat_over_time(images, n_timesteps):
    """(B, C, H, W) -> (B, T, C, H, W): show the same image at every timestep."""
    return images.unsqueeze(1).expand(-1, n_timesteps, -1, -1, -1)


N_IMAGENET = 1000
HEAD_FORMAT = "cordsnet_things_head_v1"


@dataclass
class Heads:
    """Where each head sits in the model's output, and the THINGS class order."""
    imagenet: slice
    things: slice
    n_outputs: int
    things_classes: list
    things_is_overlap: np.ndarray
    things_imagenet_classes: list
    _index: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._index = {c: i for i, c in enumerate(self.things_classes)}

    def labels(self, concepts, device=None):
        """THINGS class index for each concept name (LongTensor). Unknown names raise an error."""
        concepts = [str(c) for c in concepts]
        unknown = sorted(set(c for c in concepts if c not in self._index))
        if unknown:
            raise KeyError(f"{len(unknown)} concepts not in the THINGS head, e.g. {unknown[:5]}")
        return torch.tensor([self._index[c] for c in concepts], dtype=torch.long, device=device)


def load_things_head(path):
    """The THINGS head file as a dict (see the module docstring), with shapes checked."""
    head = torch.load(path, map_location="cpu", weights_only=True)
    assert head.get("format") == HEAD_FORMAT, f"{path}: not a {HEAD_FORMAT} file"
    sd, n = head["state_dict"], len(head["classes"])
    g, v, b = sd["parametrizations.weight.original0"], sd["parametrizations.weight.original1"], sd["bias"]
    assert g.shape == (n, 1) and v.shape == (n, 512) and b.shape == (n,), \
        f"unexpected THINGS head shapes {tuple(g.shape)} {tuple(v.shape)} {tuple(b.shape)} for {n} classes"
    assert len(head["is_overlap"]) == n and len(head["imagenet_classes"]) == n
    return head


def build_cordsnet_things(checkpoint_path, things_head_path, trainable=True, **model_kwargs):
    """Pretrained CordsNet-R8 whose classifier layer is weight_norm(Linear(512, 1000 + n_things))
    = [ImageNet head (from the checkpoint); THINGS head (from things_head_path)].

    trainable: True -> every parameter trainable except CordsNet's fixed time constants;
               False -> all frozen (as build_cordsnet).
    model_kwargs: CordsNet settings (n_timesteps, idle_timesteps, dt, tau, ...), defaults as in
               DEFAULT_MODEL_KWARGS.

    Returns (model, heads, info).
    """
    model, info = build_cordsnet(checkpoint_path, trainable=trainable, n_classes=N_IMAGENET, **model_kwargs)
    head = load_things_head(things_head_path)
    n_things = len(head["classes"])
    n_out = N_IMAGENET + n_things
    old = model.classifier[3]
    assert isinstance(old, torch.nn.Linear) and old.in_features == 512 and old.out_features == N_IMAGENET, \
        f"unexpected CordsNet classifier layer: {old}"

    new = torch.nn.utils.parametrizations.weight_norm(torch.nn.Linear(512, n_out, bias=True))
    sd = head["state_dict"]
    with torch.no_grad():
        p_old = old.parametrizations.weight
        new.parametrizations.weight.original0.copy_(torch.cat([p_old.original0.detach().cpu(), sd["parametrizations.weight.original0"]], 0))
        new.parametrizations.weight.original1.copy_(torch.cat([p_old.original1.detach().cpu(), sd["parametrizations.weight.original1"]], 0))
        new.bias.copy_(torch.cat([old.bias.detach().cpu(), sd["bias"]], 0))
        # check: the two parts are exactly the original ImageNet head and the stored THINGS head
        assert torch.equal(new.weight[:N_IMAGENET], old.weight.detach().cpu()), "ImageNet rows changed"
        assert torch.equal(new.bias[:N_IMAGENET], old.bias.detach().cpu()), "ImageNet bias changed"
        g, v = sd["parametrizations.weight.original0"], sd["parametrizations.weight.original1"]
        assert torch.allclose(new.weight[N_IMAGENET:], g * v / v.norm(dim=1, keepdim=True), atol=1e-6), \
            "THINGS rows differ from the stored head"

    model.classifier[3] = new
    model.n_classes = n_out
    if trainable:
        model.trainable_parameter_names = list(model.state_dict().keys())
    else:
        for p in new.parameters():
            p.requires_grad = False

    heads = Heads(imagenet=slice(0, N_IMAGENET), things=slice(N_IMAGENET, n_out), n_outputs=n_out,
                  things_classes=[str(c) for c in head["classes"]],
                  things_is_overlap=np.array(head["is_overlap"], dtype=bool),
                  things_imagenet_classes=[list(c) for c in head["imagenet_classes"]])
    info = {**info, "n_classes": n_out,
            "heads": {"imagenet": [0, N_IMAGENET], "things": [N_IMAGENET, n_out]},
            "things_head": {"path": str(Path(things_head_path).resolve()), "n_classes": n_things,
                            "description": head.get("description", "")}}
    return model, heads, info
