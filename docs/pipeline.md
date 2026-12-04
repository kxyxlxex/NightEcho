# How to run every step

Every coded step of the proposal has a `nightecho` subcommand (Python) or
lives in the Android app (`app/`). Run `poetry run nightecho -h` for the list.
Data and outputs stay under `data/` and `reports/`, which git ignores.

## Quick check (no real data needed)

```sh
poetry run pytest -q                 # python tests, including known-answer and leakage tests
poetry run nightecho demo            # synthetic cohort -> simulator -> features -> splits -> stage 1 -> report
poetry run nightecho scripted        # objective O5 on simulated bedroom trials
cd app && gradle testDebugUnitTest   # kotlin ports against python (parity vectors)
cd app && gradle connectedDebugAndroidTest   # the app on a connected phone or emulator (ci runs it on an emulator)
```

The demo uses synthetic sleep studies generated from textbook patterns. Its
numbers show the pipeline works, not that RBD can be detected.

## Phase 1: public data

| step | command | notes |
|---|---|---|
| 1.1 download CAP | `nightecho download --groups rbd,control` | shows the total size and asks first; checks SHA-256; `--stream` preprocesses each night and deletes its EDF so the whole set fits in a Codespace |
| 1.2-1.3 load and label | `nightecho preprocess --groups rbd` | Kyle's `channel_map`; `cap_data.aligned_grid` for the 30 s label grid; R&K to AASM (S3+S4 to N3, MT to unknown) |
| 1.4 subjects table | `nightecho age-sex` then `nightecho cohort` | writes `data/metadata/cap_age_sex.csv` and `data/metadata/cohort.csv` (channels, age, sex, include, reason) |
| 1.5 quality plots | `nightecho qc` | one figure per night in `reports/qc/` |
| 1.6 preprocess | part of `preprocess` | belt low-pass 2 Hz to 10 Hz; leg EMG high-pass 10 Hz, rectify, 2 Hz envelope, 10 Hz; rail epochs become NaN |
| 1.7 pre-training set | `nightecho pretrain-prep --p18 <folder>` or `--mesa <folder>` | MESA needs an approved NSRR request |
| 1.8 data card | `nightecho datacard` | `docs/data-card-generated.md` |

Generic `DX1-DX2` / `SX1-SX2` leg channels are used only after someone
verifies them and adds a row to `data/metadata/channel_overrides.csv`
(`record_id,standard_name,label,verified_by,note`). This keeps Kyle's rule of
not mapping unverified labels.

## Phases 2-3: simulator and features

| step | command |
|---|---|
| 2.1-2.6, 2.8 simulate 3 versions per night | `nightecho simulate --input data/processed/cap --versions 3 --jobs 4` |
| 2.7 sanity check on 20 nights from every group | `nightecho sanity --n 20` |
| 3.1-3.8 features (parquet per night) | written by `simulate` next to the simulated nights |
| 3.7 known-answer unit tests | `pytest tests/test_simulator_features.py` |

## Phases 4-7: staging, RBD screening, validation

| step | command |
|---|---|
| 7.1 lock splits before training | `nightecho splits` then `nightecho splits --lock` |
| 7.3 pre-register | review and date `docs/analysis_plan.md`, commit it before the final run |
| 4.4 pre-train the stager | `nightecho simulate --input data/processed/pretrain --out data/sim/pretrain --features data/features/pretrain --versions 1` then `nightecho pretrain` |
| 4.1-4.8, 5.1-5.10, 7.2 nested LOSO | primary (as run): `nightecho stage1 --stager gbt`; pre-registered secondary: `nightecho stage1 --stager nn --pretrained models/stager_pretrained.pt --out reports/stage1_nn` |
| 7.4-7.8 statistics, figure, table, limits | `nightecho report` |

With the locked 24-subject cohort, the neural grid is 24 x 9 x 4 = 864 stager
fits (about 60 CPU hours). On a GPU notebook (`notebooks/stage1_gpu.ipynb`)
split it with `--folds 0-11` and `--folds 12-23`; results are written per fold
and runs resume. A run refuses to resume from fold files made with other
settings, so give each stager its own `--out`.

Stage 1b (the RBD-trap fix, plan in [`analysis_plan_stage1b.md`](analysis_plan_stage1b.md)):

| step | command |
|---|---|
| repeated splits, locked | `nightecho splits --cohort data/metadata/cohort.csv --repeats 10 --out data/metadata/splits_stage1b.json` then `--lock` |
| run (10 repeats x 4 folds, two stagers) | `nightecho stage1b --jobs 2` (`--repeats 0-4` to split across machines) |
| statistics and table | `nightecho report-1b` |

## Phase 8: phone

| step | where |
|---|---|
| 8.1 test WAV | `nightecho chirp-wav` |
| 8.2 phone response check | `nightecho phone-check recording.wav` |
| 8.3 first proof of concept | `nightecho process-recording recording.wav` |
| 8.4-8.5, 8.9-8.10 | the app: `SonarService`, `AudioEngine`, `Frontend`, `Chain`, screens; dropped frames and battery temperature are logged every minute |
| 8.6 parity check | `nightecho parity` writes vectors; `cd app && gradle testDebugUnitTest` compares Kotlin with Python |
| 8.7 export models | `nightecho export --results reports/stage1 --yamnet`; the TFLite stager comes from `nightecho.deploy.export.export_stager_tflite` (int8 weights, float activations: full-integer calibration crashes TensorFlow's converter on the LSTM; the result is checked against PyTorch). The RBD model ships as JSON because TFLite has no tree ensembles. `export --results` and `final-model` refuse an RBD model whose run missed its pre-registered target; `--unvalidated` exports it for app testing, and the app then shows no screening result. |
| 8.8 encrypted storage | SQLCipher database keyed through the Android Keystore; nothing leaves the phone unless the user exports a night (morning summary, "Export this night for the study") |

Building the app: `bash scripts/setup_android_sdk.sh` (you accept the Android
SDK license yourself), then `cd app && gradle assembleDebug`.

## Phase 6: dementia and autism

Python: `nightecho.modules.dementia` and `nightecho.modules.autism`. App:
`analysis/Modules.kt`. Caregiver alerts use `server/relay.py` (Firebase Cloud
Messaging, HMAC-signed requests, escalation to a second caregiver). To enable
them:

1. Create a Firebase project and put its `google-services.json` in `app/`.
2. Deploy the relay (Dockerfile included) with a households file like
   `server/households.example.json` (one long random secret per household).
   Set `NIGHTECHO_STATE` to a file on a persistent disk so caregiver
   registrations survive restarts.
3. Set `nightecho.relayUrl` in `app/gradle.properties` and build the app.
4. On each phone, open Caregiver alerts, choose what the phone is (the
   sleeper's, the first or the second caregiver's), and enter the same
   household id and secret. A caregiver's phone registers with the relay when
   you press Save and shows whether that worked.

The sleeper's phone waits for the alert delay before deciding, so a return to
bed within it cancels the alert. It retries a failed send four more times, 2 to 16 s apart, and
logs the relay's answer for each alert (`alert_relay` events). A second
caregiver is alerted only if the first has not pressed "I'm on it" within the
household's `escalation_s`.

## Phase 9: human testing analysis

The phone files come from the app: on the morning summary, "Export this night
for the study" shares `nightecho_<date>_phone_epochs.csv` (breathing rate per
30 s) and `nightecho_<date>_app_events.csv` (bed exits, movement bursts and
other events, in seconds from the start of monitoring; the first row gives the
wall-clock start). No audio is exported.

| step | command |
|---|---|
| 9.4 Bland-Altman, phone vs Vernier belt | `nightecho bland-altman --phone phone_epochs.csv --belt belt.csv` |
| 9.6 scripted trials | `nightecho stage3 --video video_events.csv --app app_events.csv --quiet-hours 1.5` |
| 10.4 pilot precision | `nightecho power --auc 0.85 --pos 30 --neg 30` |

## Not code (the team does these)

Award Force, roles and meetings (0.1-0.2), the MESA request (0.5), the novelty
search itself (0.6, template in `docs/prior_art_log.md`), mentor emails (0.7,
10.1-10.3), buying the belt, phone and drive (0.8-0.9), consent forms, the data
plan and IRB (9.1-9.2, 10.5), running the home nights and trials (9.3, 9.5,
9.7-9.8), parent and therapist interviews (6.9), the brief, video and fee
(11.1-11.3, 11.5-11.7). The iOS version (8.11) is optional in the proposal
and was left for after Android works.

## Findings from building it

1. **Shallow breaths and the 10 s average.** Taking the phase after
   subtracting a 10 s moving average compresses shallow breaths to nearly the
   same apparent depth as normal ones, which would hide the 50% drops the
   breathing-pause gate looks for. The chain estimates the still-object vector
   as the centre of the circle the echo traces, which keeps depth (5.0 mm true,
   4.8 mm recovered on simulated audio).
2. **Change energy per bin.** Summing frame-to-frame change over 30 bins lets
   noise hide leg movements, and summing squared change lets close-range
   breathing trigger bursts. Dividing each bin's change energy by its own
   5-minute median fixes both.
3. **Legs outside the window.** With the chest at up to 1.5 m and legs 0.3-0.8
   m beyond, many simulated legs sit past the 1.5 m window. The sanity check
   reports those nights separately; consider widening the motion window.
4. **Range folding.** A 10 ms chirp is unambiguous only to 1.715 m. A bed
   partner at 2.0 m folds back to about 0.29 m. The simulators now model this.
5. **Bed exits need a visible sleeper.** The exit detector arms only after the
   sleeper has been seen well above noise, otherwise a faint sleeper looks
   like an empty bed.
6. **CAP channels.** Kyle's header audit found clearly labelled chest belts in
   only 31 non-narcolepsy records and explicit tibialis labels in 4. The 103-subject
   Stage 1 in the proposal is not supported by the data: after the channel and
   quality checks, the locked cohort has 24 subjects (12 RBD). The pipeline runs
   on whatever `cohort.csv` includes.
7. **rbd10 and rbd11 are one recording.** Their EDFs on PhysioNet are
   byte-identical with different hypnograms; only rbd10 is used.
8. **Declared vs stored digital range.** Many CAP headers declare a narrow
   digital range but store the full 16-bit range with the same scale. Only
   values at -32768 or 32767 are clipping.
9. **Hypnogram phase.** ins3's scoring is 10 s off the 30 s grid and rbd14's
   starts 30 s before its EDF; `cap_data.aligned_grid` handles both.
10. **Bed exits on real nights.** "Below 10% of the usual level" fired about 14
    times per lab night; "below 1.5x the noise floor" fires about once, and
    still catches every simulated exit within about 6 s.
11. **Sleep-lab belt failures.** Clipped or flat belt epochs are treated as not
    recorded (no labels, no index time) and filled with typical breathing so
    the simulated person does not look like they left the bed.
12. **Remaining breathing limit.** During very shallow breathing the circle fit
    is ill-conditioned and the chain falls back to the moving-average residual,
    which inflates depth. Breath shape and rate stay right (per-epoch r >= 0.95
    on 71 of 72 night versions) but whole-night r drops below 0.9 on some nights.
    A range-folded bed partner can also take the lock for a while.
