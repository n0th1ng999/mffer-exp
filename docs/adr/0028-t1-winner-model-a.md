# 0028. T1 winner: model A, chosen for size and inference time over B's validation lead

- **Status:** Accepted, 26 Nov 2026
- **Where:** `configs/v2/` (T3a, T3b, T5 configs for model A only; `t1_a_aug.yaml`)
- **Amends:** [0026](0026-protocol-4-selection-score.md) (the winner rule)

## Context

T1 (protocol 4, splits 0-2): mean val_score A 0.707 (0.717 / 0.678 / 0.726), B 0.752 (0.731 / 0.761 / 0.765);
mean test score A 0.693, B 0.707. B's lead is mostly RAVDESS (2 validation actors per split) and shrinks to
0.014 on test. Costs: A 0.30 M parameters (1.2 MB per FL update), 3.5 ms per clip; B 12.9 M trained
(52 MB per update) plus ~95 M frozen encoder parameters every kiosk must run, 6-9 ms per clip before encoders.

## Decision

The author chose **model A** for the federated tests (26 Nov 2026): for kiosks, model size, communication and
inference time matter more than B's 0.045 validation lead (0.014 on test). ADR 0026's rule (highest mean
val_score) still selects within A: `t1_a` vs `t1_a_aug` (augmentation, ADR 0021); the better one is the model
of T3a, T3b and T5.

## Consequences

- The paper reports B as "better on validation, comparable on test, at ~40x the trained parameters and a
  ~95 M-parameter frozen encoder per kiosk", and A as the deployed model.
- B's federated variant is not run; T6 reports its FL cost from its size (MB per round) only.
