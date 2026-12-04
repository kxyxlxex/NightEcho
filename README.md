# NightEcho

A research prototype for contactless sleep monitoring with phone sonar.

## Status

- Every codable step of the proposal is built: CAP data prep, the
  PSG-to-sonar simulator, features, sleep staging, the RBD index, validation,
  the Android app and the caregiver alert relay. See
  [how to run every step](docs/pipeline.md).
- The RBD screen has not reached its target on the CAP simulation benchmark:
  subject-level AUC 0.14 in [Stage 1](docs/results/stage1_cap_2026-11-26/README.md)
  and 0.56 in [Stage 1b](docs/results/stage1b_cap_2026-11-26/README.md), against
  a pre-registered target of 0.85. REM detection from sonar breathing is the
  bottleneck.
- The app's signal processing and models are unit-tested against the Python
  code, and CI runs the app on an Android emulator (every screen, the setup
  check, a short night into the encrypted database, the study export). It
  has not yet been run on a real phone, which is the only way to check the
  sonar itself, and no screening model ships in it.

## Folders

- `src/nightecho/`: shared Python tools, starting with CAP data prep
- `data/raw/`: local source files, ignored by git
- `data/metadata/`: record inventory and inclusion decisions
- `data/interim/`: parsed annotations and header reports, ignored by git
- `data/processed/`: cleaned signals for later experiments, ignored by git
- `src/nightecho/sonar/`: chirp, front end and the shared sonar chain (steps 5-10)
- `src/nightecho/sim/`: PSG-to-sonar simulator, sanity check, scripted trials
- `src/nightecho/features/`, `staging/`, `rbd/`, `modules/`, `validation/`, `pipeline/`: phases 3-7
- `src/nightecho/deploy/`: phone export and parity vectors
- `app/`: Android app (Kotlin, Compose); `server/`: caregiver alert relay; `website/`: project site
- `docs/`: data notes and lab notebook
- `reports/`: generated figures and results, ignored by git
- `tests/`: Python tests (known-answer, leakage, statistics, relay)

## Codespaces development

Open the repository in a Codespace: `.devcontainer/` sets up Python 3.12,
Poetry, JDK 17 and Gradle, then installs the project into `.venv`. The Android
SDK is a separate step because you have to accept its license yourself:
`bash scripts/setup_android_sdk.sh`.

```sh
poetry run pytest -q        # all python tests
poetry run nightecho -h     # one subcommand per proposal step
poetry run nightecho demo   # synthetic end-to-end dry run
cd app && gradle testDebugUnitTest assembleDebug   # kotlin parity tests and the apk
```

See [how to run every step](docs/pipeline.md) for the full map from proposal
steps to commands, what is not code, and what building it revealed.

The original CAP tools below still work unchanged. Kyle's earlier setup used
CPython 3.14.2 and Poetry 2.5.2; the dev container pins 3.12 because the
TensorFlow Lite export needs it.

```sh
poetry env use python3
poetry check --lock
poetry sync
poetry run python -m unittest discover -s tests -v
```

The source tools also run directly with Python 3.11 or newer:

```sh
PYTHONPATH=src python3 -m nightecho.cap inventory
PYTHONPATH=src python3 -m nightecho.cap stages --record n1
PYTHONPATH=src python3 -m nightecho.cap inspect --record n1
```

The stage command needs `data/raw/cap/n1.txt`. The inspect command needs
`data/raw/cap/n1.edf` and reads only its header, without loading signal samples.
`nightecho download` (and `download-p18`) print the total size and ask before
fetching anything; large downloads still need the team's approval. With
`--stream`, each night is preprocessed and its raw file deleted, so disk use stays small.
All tool outputs stay inside this project.

See [data notes](docs/data.md) for the source, scope, and next steps.

To align annotations and check channel availability for a local recording:

```sh
PYTHONPATH=src python3 -m nightecho.prep --record n16
```

This writes a small epoch CSV and a prep report under `data/interim/cap/`.

To load a local CAP recording and print waveform quality and label counts:

```sh
poetry run python -m nightecho.waveform --record n8
```

In Python, `nightecho.waveform.load_night("n8")` returns calibrated waveforms
at their native rates, channel metadata, missing channel names, and the
30-second label grid. Call `waveform.epoch_samples(epoch)` for the samples
in that epoch. Keep the paired EDF and annotation files in `data/raw/cap/`.
