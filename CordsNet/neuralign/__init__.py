"""
neuralign: shared code for fine-tuning CordsNet-R8 on object recognition with time-resolved CKA
alignment to neural data (TVSD; V1, V4, IT). Used from Round 5 on; Rounds 1-4 keep their own code.

Modules
  model          CordsNet-R8 from the authors' checkpoint; ImageNet + THINGS heads
  data           THINGS cache on the GPU; one-day THINGS batches (every image used every epoch)
  imagenet       ImageNet training images with CordsNet's augmentation
  recording      BinRecorder: layer activity per 10 ms bin (only the layers / bins needed)
  cka            CKA estimators (CKA_0, CKA_S, CKA_C)
  losses         weighted CE (steps 70-99), CKA_S per bin, CKA loss, alignment targets
  evaluate       per-epoch evaluation on the val split (CKA, THINGS head)
Scripts (run from CordsNet/ as python -m neuralign.<name>)
  train          training (config: see Round5/configs)
  memtest        GPU memory / speed per batch size
  eval_imagenet  ImageNet-val accuracy over time of saved checkpoints
"""
