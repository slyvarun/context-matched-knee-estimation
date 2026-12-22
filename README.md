# Context-matched knee estimation

Analysis software for **Context-Matched Sensor Evaluation for Contralateral Knee-Angle Estimation**, by Sai Varun Degala and K. E. Ch. Vidyasagar, Osmania University. Prepared for Biomedical Engineering Letters; this is not an accepted article or validated clinical device.

This repository intentionally contains **source code, analysis protocols and three cohort-level aggregate result tables only**. It contains no raw recordings, participant-level inputs or predictions, individual exclusion logs, clinical metadata, trained models or manuscript files. The full local reproducibility bundle remains separate. Running the scripts against the original public datasets regenerates participant-level outputs locally.

## Main finding

EMG gains depend on the comparison model's context and representation. Gains over EMG-derived phase do not establish the benefit of adding an independent sensing modality. In the event-free BLISS analysis, tree-model augmentation intervals include zero. The small raw-window CNN has IMU MAE 11.735 degrees versus 13.758 degrees with EMG added: a gain of -2.023 degrees, conditional 95% interval [-4.308, -0.398]. This result applies to the tested model and partition, not all temporal models.

## Source datasets

- Schreiber--Moissenet, Figshare version 8: https://doi.org/10.6084/m9.figshare.7734767 ; article https://doi.org/10.1038/s41597-019-0124-4.
- BLISS, Bath archive version 3: https://researchdata.bath.ac.uk/1425/ ; https://doi.org/10.15125/BATH-01425.
- Earlier exploratory SAME-Limb background: https://huggingface.co/datasets/Tdongxu/A_Synchronized_Lower_Limb_AMG_sEMG_and_Mocap ; https://doi.org/10.57967/hf/9950. This release focuses on the two external cohorts.

Acquire source data from their original repositories and retain their license notices. Schreiber--Moissenet and BLISS data are CC BY 4.0. The root MIT license applies only to this project's new analysis code; it does not relicense source data or dependencies. GitHub supplies a versioned URL, not an archive DOI.

## Reproduction

Use Python 3.10; install `pip install -r requirements-external-validation.txt`. The recorded CNN run used PyTorch 2.13.0+cpu. After installing pytest, run `python -m pytest tests/test_bliss_raw_cnn.py` for the raw-CNN unit checks. No GPU is required.

Read the named plans under `docs/bilateral_journal/` before fitting. They record local analysis chronology, not public preregistration. The 20 December note that publication was unauthorized records the status on that date; the authors subsequently authorized this narrower code release on 22 December.

### BLISS from a fresh clone

1. Download the archive listing from the original BLISS version 3 source. Save a UTF-8 `data/external_candidate_audit_20261213/bliss.txt` containing the absolute ZIP URLs for all 21 participants from that source page. This is metadata, not the recordings. The `bootstrap_bliss_metadata.py` helper retrieves and resolves those links; inspect the output and stop if the source inventory has changed.
2. Run `python audit_bliss_candidate.py`, then `python build_bliss_manifest.py`, then `python fetch_bliss_cached.py`. The downloader writes required CSV recordings and per-participant receipts under `data/raw/bliss/`. Several GB may be transferred.
3. Run `python prepare_bliss_validation.py` for the initial phase-matched representation, followed by `python run_bliss_validation.py --workers 2` if reproducing the initial phase results.
4. Run `python prepare_bliss_event_free.py`, then `python run_bliss_event_free.py --workers 2`. These generate the event-free features and three repeated nested tree comparisons.
5. Run `python prepare_bliss_raw_cnn.py`, then `python run_bliss_raw_cnn.py --workers 2`. The CNN uses all 27,208 event-free endpoints, the last 377 native analog samples per endpoint, training-only standardization, three inner participant folds and five outer folds (seed 214). It requires the original raw analog CSVs, not only summary features.
6. Run `python docs/bilateral_journal/verify_raw_cnn.py` after both tree and CNN runs. This replays the ten final CNN checkpoints and recomputes the matching seed-214 model table. Other `verify_*.py` scripts check their named experiments and require the corresponding local outputs.

### Schreiber--Moissenet

Run `python fetch_external_gait.py`, then `python prepare_external_gait.py`. The preparation script reads the downloaded source archives. `run_external_past_phase.py` generates the phase caches required by `run_matched_phase_accuracy.py`. Run `run_phase_robustness.py` and `run_speed_free_review.py` for the repeated nested comparisons. The donor, conditional-permutation, residual and synthetic scripts have separate named plans and outputs.

Keep output directories when resuming an interrupted run; completed checkpoints are hash-checked. To intentionally refit an existing analysis, move its completed output folder aside first. Do not combine files from different protocols. The source versions and extraction counts are fixed checks; a changed source should be investigated rather than silently accepted.

## Interpretation and disclosure

Intervals condition on fitted predictions and omit complete retraining uncertainty. BLISS has only 17 included participants and two females. No clinical threshold, rehabilitation outcome, hardware synchronization or upstream filtering causality was independently validated. The small CNN's bounded search is not an exhaustive temporal-model benchmark.

OpenAI Codex assisted with code, experimental implementation, numerical checks, figures and manuscript drafting. Automated verification is not independent author review. The latest follow-ups still require author approval before journal submission.

`RELEASE_MANIFEST.json` records all included files and hashes. `python verify_release.py` verifies the distribution. No participant-level data are included in this manifest or release.
