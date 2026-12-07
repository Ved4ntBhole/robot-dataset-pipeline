# Versioned snapshots and the release gate

Code: `src/rdp/snapshot.py`. Tests: `tests/test_snapshot.py`.

```powershell
rdp snapshot                     # freeze current data + fresh validation into snapshots/vN; exit 1 if rejected
rdp verify v3                    # recompute every hash; fail on any changed / missing / extra file
rdp verify v3 --reproduce        # also re-convert from raw data and compare with the snapshot
```

## What a snapshot contains

```
snapshots/v3/
  manifest.json          everything below, plus provenance (committed to git)
  manifest.sha256        hash of manifest.json (committed)
  data/aloha.parquet     unified data (NOT in git: large, and reproducible)
  data/so100.parquet
  data/*_conversion_log.json   (committed)
  fk/*_ee_paths.parquet  end-effector paths (NOT in git)
  reports/               validation reports, freshly run on exactly this data (committed)
```

Snapshots are **immutable**. `rdp snapshot` never overwrites an existing version; it builds in a
temporary folder and renames it into place, so a crash can't leave a half-written `vN`.
**Validation is re-run inside `rdp snapshot`**, so the reports always describe the data next to
them, never an older run.

## manifest.json

| key | contents | why |
|---|---|---|
| `snapshot`, `status`, `created_utc` | version, `released`/`rejected`, time | identity |
| `code` | git commit, whether code differed from it, which files | which code made this |
| `environment` | Python, platform, numpy, pandas, pyarrow, mujoco, huggingface_hub versions | library changes can change output |
| `sources` | per dataset: Hub repo, pinned revision, codebase version, **SHA-256 of every raw file** | proves which input bytes were used |
| `registry` | combined hash + per-file hashes | units, offsets and thresholds are part of the recipe |
| `menagerie_commit` | MuJoCo model version | FK results depend on the model |
| `conversion` | target rate, pad size | key conversion parameters |
| `counts` | per dataset: episodes, rows, source frames, skipped episodes | quick sanity check and release notes |
| `validation` | the full validation summary (overall + per stage, per check, flagged episode ids) | quality at release time |
| `gate` | every rule with pass/fail and detail | why it was released or rejected |
| `files` | per file: `sha256`, `bytes`, and for Parquet a `content_sha256` | integrity |

**Two hashes for Parquet.** `sha256` is the exact file bytes. `content_sha256` hashes only the
table's values (schema metadata removed), so `--reproduce` can tell "same data, different file
encoding" (for example, a different pyarrow version) apart from "different data".

**Hashes catch accidents, not attackers.** They detect a rewritten, truncated, partially copied or
hand-edited file. Someone deliberately editing both a file and the manifest wouldn't be caught;
that would need signing (for example, a signed git tag or a GPG signature on `manifest.sha256`).

## Release gate

A snapshot is **released** only if every rule passes; otherwise it's kept, marked `rejected`, for
inspection.

| rule | passes when | why |
|---|---|---|
| `no_errors_in_released_data` | no `error` finding in converted or FK checks | errors mean data that can't be right (NaN, time backwards, impossible units, broken padding) |
| `flagged_fraction` | ≤ 5% of each embodiment's episodes flagged | a few borderline episodes are normal and get listed for review; a systematic bug (wrong unit, wrong sign) flags most episodes and must block |
| `registry_consistent` | registry matches the MuJoCo models and each dataset's `info.json` | the recipe must agree with its inputs |
| `data_matches_registry` | the unified files were converted with the current registry (hash in the Parquet footer) | stops releasing data made with an older recipe |
| `code_committed` | no modified tracked files (outside `data/`, `snapshots/`) and no untracked files in `src/`, `registry/`, `scripts/`, `tests/`, `pyproject.toml`, `requirements.txt` | the recorded commit must actually be the code that ran; a stray log or notes file elsewhere can't change results and doesn't block |

Flagged episodes are **not removed**. They're released and listed in
`manifest.validation.overall[].flagged_episodes`, so a training job can exclude them or a reviewer
can check them. Removing them silently would hide information.

## History

| version | status | why |
|---|---|---|
| v1 | rejected | `data_matches_registry` failed: the unified data had been converted before the FK thresholds were added to the registry. The gate caught a real stale-data mistake on its first run. Kept as a record. |
| v2 | released | all rules pass; 1 of 100 episodes flagged (`aloha:000039`); `rdp verify v2 --reproduce` rebuilds byte-identical data from the raw files |
| v3 | released | final code (`83f96e1`); identical data and results to v2. The whole pipeline, run from a fresh clone with `scripts/run_all.ps1` (375 s), produced a v3 with the same gate result and byte-identical evidence docs and plot |

## Across platforms

`make all` from a fresh clone on Ubuntu 24.04 (WSL, Python 3.12.3) gave the same gate result and
built a snapshot whose unified Parquet files, validation reports and summary are byte-identical to v3
built on Windows (Python 3.13.1): 23 of 27 manifest hashes match. The evidence docs and review checklist
were byte-identical too. The four that differ:

- `data/*_conversion_log.json` (2): same JSON, but v3's copies have Windows line endings. They were
  converted before commit `0b6cc69` made the logs LF, and the gate checks the registry hash, not the code
  version, so the older file was reused. `--reproduce` compares the Parquet content, not the logs.
- `fk/*_ee_paths.parquet` (2): end-effector coordinates differ by at most 4e-16 m, in the last bit of a
  float64. Different compilers and maths libraries round differently. No validation result changes.

The end-effector plot PNG also differs (same reason, plus font rendering). So exact hashes are
reproducible per platform; across platforms, the data is exact and the FK outputs agree to rounding.

## In a fresh clone

The Parquet files aren't in git, so `rdp verify v3` reports them missing. Run `rdp fetch-models`,
`rdp download`, then `rdp verify v3 --reproduce`: this checks the raw files' hashes against the
manifest, re-converts, and compares content hashes with the snapshot.
