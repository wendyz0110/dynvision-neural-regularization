"""
CordsNet-R8 with top-down feedback connections (Round 5 experiment; not yet in neuralign).

DynVision's CordsNet has no feedback (its `feedback` argument is unused). This adds feedback
connections with DynVision's own Feedback module (as in its DyRCNN model): the delayed output of a
higher layer, passed through a 1x1 convolution (channels) and nearest-neighbour upsampling (space),
is added to the input of a lower layer, next to its feedforward and skip input, at every time step:

    input(target, t) = feedforward + skip + W_fb * upsample(output(source, t - t_feedback))

Default connections, matching the aligned areas: layer8 -> layer6 (IT -> V4), layer6 -> layer2
(V4 -> V1). Shapes:
    layer8 (512 x 7 x 7)   -> input of layer6 (256 x 14 x 14): 1x1 conv 512 -> 256, upsample x2
    layer6 (256 x 14 x 14) -> input of layer2 (64 x 56 x 56):  1x1 conv 256 -> 64,  upsample x4

Details:
  - weights start at 0, so at initialization the model is exactly the pretrained CordsNet; the
    feedback is learned during fine-tuning (no weight norm on these convs: it is undefined at 0);
  - delay t_feedback (ms; integer number of steps): a source layer runs after its target within a
    time step, so delay_index = t_feedback / dt gives the source's output t_feedback ms earlier;
    the source layer keeps t_feedback / dt past outputs (CordsNet keeps 2);
  - while the target has no input yet (None, before the signal reaches it in the first steps after
    the model starts), the feedback adds nothing, so the start-up of the model is unchanged;
  - integration "additive" (x + feedback) or "multiplicative" (x * (1 + tanh(feedback))).

Use build_cordsnet_things_fb exactly like neuralign.model.build_cordsnet_things; the feedback
settings come from the config's model section:
    feedback_connections: [[layer8, layer6], [layer6, layer2]]   # [source, target]; [] or absent = none
    t_feedback: 10.0                                             # ms
    feedback_mode: additive
"""
import torch
from torch import nn
from dynvision.model_components.layer_connections import Feedback

import neuralign.model as nm

# CordsNet-R8 shapes: layer -> (input channels, input size, output channels, output size)
SHAPES = {"layer1": (64, 56, 64, 56), "layer2": (64, 56, 64, 56), "layer3": (64, 56, 128, 28),
          "layer4": (128, 28, 128, 28), "layer5": (128, 28, 256, 14), "layer6": (256, 14, 256, 14),
          "layer7": (256, 14, 512, 7), "layer8": (512, 7, 512, 7)}


class TargetGatedFeedback(Feedback):
    """Feedback that adds nothing while the target layer has no input yet (x is None)."""

    def forward(self, x, h=None):
        if x is None:
            return None
        return super().forward(x, h)


def cordsnet_with_feedback(connections, t_feedback, mode):
    """A CordsNet subclass whose architecture includes the given feedback connections."""
    connections = [tuple(c) for c in connections]
    for src, tgt in connections:
        assert src in SHAPES and tgt in SHAPES and int(src[5:]) > int(tgt[5:]), f"not a top-down connection: {src} -> {tgt}"
    assert len({t for _, t in connections}) == len(connections), "at most one feedback connection per target layer"

    class CordsNetFeedback(nm.CordsNet):
        def _define_architecture(self):
            super()._define_architecture()
            ops = list(self.layer_operations)
            ops.insert(ops.index("addskip") + 1, "addfeedback")
            self.layer_operations = ops
            steps = t_feedback / self.dt
            assert steps >= 1 and float(steps).is_integer(), f"t_feedback {t_feedback} must be a positive multiple of dt {self.dt}"
            self.feedback_connections = connections
            for src, tgt in connections:
                source = getattr(self, src)
                if source.history_length < t_feedback:              # keep enough past outputs of the source
                    source._setup_hidden_state_memory(t_feedback)
                in_ch, _, _, _ = SHAPES[tgt]
                _, _, src_ch, src_size = SHAPES[src]
                fb = TargetGatedFeedback(source=source, delay_index=int(steps), in_channels=src_ch, out_channels=in_ch,
                                         kernel_size=1, scale_factor=SHAPES[tgt][1] // src_size, bias=False,
                                         integration_strategy=mode, auto_adapt=False, force_conv=True)
                nn.init.zeros_(fb.conv.weight)
                setattr(self, f"addfeedback_{tgt}", fb)

    return CordsNetFeedback


def build_cordsnet_things_fb(checkpoint_path, things_head_path, trainable=True, feedback_connections=None,
                             t_feedback=10.0, feedback_mode="additive", **model_kwargs):
    """neuralign.model.build_cordsnet_things, with feedback connections if feedback_connections is set."""
    if not feedback_connections:
        return nm.build_cordsnet_things(checkpoint_path, things_head_path, trainable=trainable, **model_kwargs)
    original = nm.CordsNet
    nm.CordsNet = cordsnet_with_feedback(feedback_connections, float(t_feedback), feedback_mode)
    try:
        model, heads, info = nm.build_cordsnet_things(checkpoint_path, things_head_path, trainable=trainable, **model_kwargs)
    finally:
        nm.CordsNet = original
    with torch.no_grad():                    # start exactly at the pretrained model
        for _, tgt in model.feedback_connections:
            getattr(model, f"addfeedback_{tgt}").conv.weight.zero_()
    if not trainable:
        for _, tgt in model.feedback_connections:
            getattr(model, f"addfeedback_{tgt}").conv.weight.requires_grad = False
    # only the feedback convolutions (the connection module also holds a reference to its source layer)
    n_params = sum(getattr(model, f"addfeedback_{tgt}").conv.weight.numel() for _, tgt in model.feedback_connections)
    info = {**info, "feedback": {"connections": [list(c) for c in model.feedback_connections], "t_feedback_ms": float(t_feedback),
                                 "mode": feedback_mode, "init": "zero", "parameters": n_params}}
    return model, heads, info
