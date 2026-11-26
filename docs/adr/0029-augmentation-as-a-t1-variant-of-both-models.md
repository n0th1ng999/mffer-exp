# 0029. Augmentation is a variant of both T1 models (T1.1 A, T1.2 B), with stored views for B

- **Status:** Accepted, 26 Nov 2026
- **Where:** `configs/v2/t1_a_aug.yaml`, `t1_b_aug.yaml`; `scripts/extract_mocanu.py --view k` (`augment_faces`);
  `mffer/data/pipeline.py` (`MOCANU_VIEWS`, `Cremad.read_mocanu(rows, views)`); `scripts/render_results.py`

## Context

After T1 the author asked for augmentation (26 Nov 2026), as a variant of each model, not a separate
experiment: T1.1 = A and A + aug, T1.2 = B and B + aug, so the A-vs-B comparison stays fair. A augments its
pixels on the fly (ADR 0021). B never sees pixels while training: its encoders are frozen and their outputs
stored (ADR 0025); flipping or cropping stored conv5 maps is not the same as flipping or cropping the face.

## Decision

- Augmentation = model A's video rule: per clip, one horizontal flip (p 0.5) and one random 200-224 px square
  crop resized to 224, applied to every frame. Audio is not augmented (A's MFCC is left as is too).
- B: the frozen encoders are run again on 4 augmented views of every clip (`--view 1..4`, seed = (row, view)),
  stored as `mocanu-view<k>.h5` (video features). While training with `augment: true`, each clip of each epoch
  takes one of the 5 views (clean + 4), drawn from derive_seed(seed, epoch, 1) as A's augmentation is.
  Validation and test always use the clean features.
- Both augmented variants run on splits 0-2 under protocol 4 and are reported next to their plain model.
  Model A (ADR 0028) goes on to the federated tests in whichever form has the higher mean val_score.

## Consequences

- B sees 5 versions of each clip, A a fresh one every epoch: B's augmentation is weaker. Reported as such.
- 4 x ~24 min of GPU and ~40 GB of disk for B's views.
