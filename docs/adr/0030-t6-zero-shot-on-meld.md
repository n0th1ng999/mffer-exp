# 0030. T6: the best federated model, zero-shot on MELD (test only)

- **Status:** Accepted, 26 Nov 2026
- **Where:** `mffer/data/meld.py`, `mffer/evaluate.py`, `configs/v2/t6_meld.yaml`, `scripts/fetch_data.py` (MELD),
  `notebooks/data_and_experiments.ipynb` Part 4 (MELD EDA)

## Context

T1–T5 use two acted studio corpora. None of them says how the model would do in a store: natural expressions,
side angles, uneven light, noise, several people in shot. No store data exists yet. MELD (Poria et al. 2019,
TV dialogue from *Friends*, GPL-3.0) has natural speech and faces, moving cameras and background noise: the
closest proxy available. Decided with the author on 26 Nov 2026: a new test T6, on the best federated model, with
MELD as test data only. The cost metrics, once informally called "T6", are reported for every test and are
just "costs".

## Decision

- **Data:** MELD's test split only (2,610 utterances, `test_sent_emo.csv`), never its train or dev splits. MELD is
  never trained on, tuned on or used for any selection. The archive is the authors' own copy (declare-lab on Hugging
  Face; the university server refused connections), pinned by SHA-256.
- **Labels:** neutral, joy, sadness, anger, fear, disgust → NEU, HAP, SAD, ANG, FEA, DIS. Surprise has no class here
  (as RAVDESS's surprised): its emotion and valence are masked. Primary valence = from the emotion
  (`cremad.VALENCE`), the definition the model was trained on. Secondary: predicted valence against MELD's
  annotated sentiment, on every clip including surprise. No intensity, perceived labels or age.
- **Preprocessing:** the T0 contract unchanged (ADR 0024: speech interval, YuNet alignment, CLAHE). Audio is
  extracted from the mp4 with ffmpeg at 16 kHz mono. Unreadable clips are listed in `skipped.csv`, never zero-filled.
- **Model:** the candidate config among T3a and T3b k = 2, 5, 10 with the highest mean validation score over
  splits 0–2 (`mffer.evaluate.select`, validation only). Each of its 3 split runs is scored once on all of MELD
  test, with its best weights and its pooled audio statistics, and reported as mean ± sd over splits.

## Consequences

- MELD shows several people per shot and gives no speaker box: the largest face is taken and is not always
  the speaker. `face_share` and the EDA (Part 4.6) quantify this; it is a stated limitation.
- TV is not a store either: T6 measures transfer from a studio to uncontrolled footage, a proxy for a real kiosk.
  It is no measurement of one. A store pilot under CAPE remains future work.
- MELD's utterances are often longer than the 4 s audio window (EDA Part 4.5): the audio sees their first 4 s
  of speech. The 10 frames still span the whole utterance.
