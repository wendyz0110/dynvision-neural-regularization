"""
neuralign.eval_imagenet with the feedback model (fbmodel.build_cordsnet_things_fb). Same arguments as
neuralign.eval_imagenet; the feedback settings come from the config's model section (see fbmodel.py).

Run from CordsNet/:  python Round5/feedback/eval_imagenet.py <neuralign.eval_imagenet arguments>
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]             # CordsNet/ (neuralign) and this folder (fbmodel)

import neuralign.eval_imagenet as script  # noqa: E402
from fbmodel import build_cordsnet_things_fb  # noqa: E402

script.build_cordsnet_things = build_cordsnet_things_fb

if __name__ == "__main__":
    script.main()
