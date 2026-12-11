# CI/CD (Phase 7)

Every change reaches `main` through a pull request. GitHub Actions checks each pull request
on a clean Linux machine, and every green commit on `main` becomes versioned Docker images
in GitHub Container Registry (GHCR).

```mermaid
flowchart LR
    PR[Pull request] --> CI
    subgraph CI [CI: .github/workflows/ci.yml]
        L[lint<br/>pre-commit] --> G[gate-and-e2e<br/>quality gate + stack + smoke test]
        T[test<br/>pytest + Postgres<br/>coverage >= 80%]
    end
    CI -->|all green| M[Merge to main]
    M --> CI2[CI again on main]
    CI2 -->|success| CD[CD: .github/workflows/cd.yml<br/>build + push images]
    CD --> R[(GHCR<br/>api / dashboard / mlflow<br/>:git-sha and :latest)]
    R -.->|Phase 8| S[Server]
```

---

## 1. CI: what runs on every pull request

| Job | What it does | Why |
|---|---|---|
| **lint** | `pre-commit run --all-files`: Ruff lint + format, trailing whitespace, YAML/TOML syntax, large files, private keys. Phase 9: `promtool check config` + `promtool test rules` on the alert rules | The same hooks as `git commit`, but they cannot be skipped with `--no-verify`; a broken alert rule fails the build instead of staying silent in production |
| **test** | All tests with `--cov-fail-under=80`, including the integration tests against a **real PostgreSQL 16** service container | Catches "works on my machine" (Windows laptop vs Linux) and SQLite-vs-Postgres differences (Phase 4 found a foreign-key bug that only Postgres showed) |
| **gate-and-e2e** | Downloads the real dataset (cached), runs the **model quality gate**, builds the three images, **scans them with Trivy**, starts the whole Compose stack, runs the **smoke test** | Proves the model is still good AND the containers built from this exact commit work together |

Details worth knowing:

- **Linux dependencies.** `requirements*.txt` were compiled on Windows. CI applies the same
  two rules as the Dockerfiles: drop Windows-only packages (`pywin32`, `pywinpty`) and use
  `xgboost-cpu` instead of `xgboost` (saves ~420 MB of unused NVIDIA libraries).
- **Secrets.** The stack in CI uses random passwords and keys generated for that run only,
  masked in the logs. No repository secret is needed.
- **Caches.** pip downloads, pre-commit environments, the dataset (keyed by its checksums)
  and Docker layers (`type=gha`) are cached between runs.
- **Concurrency.** A new push to the same pull request cancels the run still in progress.

## 2. The model quality gate (Step 7.2)

```powershell
python -m fraud.training.quality_gate                    # check: exit code 1 = regression
python -m fraud.training.quality_gate --update-reference # accept new numbers (commit the file)
```

Unit tests show the code *runs*. They cannot show the model is still *good*. The gate
retrains the champion recipe ([`configs/best_params_lgbm.json`](../configs/best_params_lgbm.json))
and compares validation PR-AUC with the reference in
[`configs/quality_gate.json`](../configs/quality_gate.json).

**Why a sample, and why this sample.** Full training on 1.3M rows on every pull request is
slow, so the gate uses a fixed **~25% of cards**, chosen by an MD5 hash of the card number,
with **all** of each card's transactions. Sampling rows at random would break the per-card
history features (a card's "spend in the last 24 h" would miss rows). Sampling whole cards
keeps them exact. Then the normal pipeline runs: time split → clean → history features →
fit on train → score **validation**.

**The test split is never used.** Test data is scored once, at final evaluation. A gate
that scored test on every pull request would slowly tune the project to the test set.

**Measured (2026-12-06):**

| | Value |
|---|---|
| Sample | 327,486 train / 70,176 validation rows, 240 validation frauds |
| Validation PR-AUC (reference) | **0.9623** |
| Recall at 0.5% false-positive rate | 0.9792 |
| Runtime | 57 s on the laptop |
| Same run on Linux (inside the API image) | PR-AUC 0.9623, identical to 4 decimals |
| Repeated run | identical |

**Does it catch regressions? (simulated pull requests, same sample)**

| Simulated change | PR-AUC | Gate |
|---|---|---|
| A strong history feature lost (`amt_sum_24h` dropped) | 0.8543 | ❌ FAIL |
| Weak hyper-parameters (40 trees, learning rate 0.02) | 0.8613 | ❌ FAIL |
| Class weighting removed | 0.9640 | ✅ pass |

The last row is an honest limit: the gate catches **large** regressions (more than the
0.01 tolerance). Changes with a small or neutral effect on PR-AUC pass. On this sample,
removing class weights is one of them: ranking quality barely changes, though the score
scale (and so the threshold) would. Judging those changes is still the reviewer's job.

**Why a tolerance at all?** Different CPUs, thread counts and library builds can change the
last decimals. The gate fixes LightGBM's thread count and turns on its deterministic mode,
and the Windows and Linux runs matched. The 0.01 margin is insurance, not noise
absorption. With 240 validation frauds, each fraud is 1/240 ≈ 0.004 of the PR-AUC average,
so a single fraud dropping from the top of the ranking to the bottom moves PR-AUC by up to
~0.004. A much smaller margin would make the gate fragile.

**Intended improvements.** When a pull request is *meant* to change the model (new
feature, retuned parameters), run `--update-reference` and commit the new
`configs/quality_gate.json`. The new reference is then visible in the diff and reviewed
like code.

**The CI model is throwaway.** In CI the gate also registers its model in the stack's
temporary MLflow, so the smoke test runs a real model. That registry is deleted at the end
of the job. The champion is still trained and registered by
`python -m fraud.training.evaluate`, a deliberate human step.

## 3. CD: images on every green commit to `main` (Step 7.3)

[`cd.yml`](../.github/workflows/cd.yml) starts when the **CI workflow finishes on `main`**
and only if it succeeded, so an image never comes from a commit with failing checks. It
builds the commit CI tested (`workflow_run.head_sha`), not whatever is newest on `main`.

| Image | Tags |
|---|---|
| `ghcr.io/<owner>/fraud-detection/api` | `<full git sha>`, `latest` |
| `ghcr.io/<owner>/fraud-detection/dashboard` | `<full git sha>`, `latest` |
| `ghcr.io/<owner>/fraud-detection/mlflow` | `<full git sha>`, `latest` |

- **The SHA tag is immutable.** `api:3f2c…` always means exactly that commit, so a
  deployment is reproducible and a rollback is "deploy the previous SHA". `latest` only
  answers "what is newest".
- **Build once, use everywhere.** Phase 8 pulls these images. It does not rebuild them.
  `docker-compose.yml` reads `IMAGE_PREFIX` and `IMAGE_TAG`:

  ```bash
  IMAGE_PREFIX=ghcr.io/<owner>/fraud-detection IMAGE_TAG=<git sha> docker compose pull
  ```

- **No personal token.** The workflow pushes with GitHub's built-in `GITHUB_TOKEN`
  (`packages: write`).
- **Visibility.** New GHCR packages are **private** by default. A server must
  `docker login ghcr.io` with a read-only token, or you make the packages public in
  GitHub → Packages → package settings. This is decided in Phase 8.

## 4. One-time repository setting (GitHub web UI)

**Protect `main`:** Settings → Branches → Add rule for `main` → *Require a pull request
before merging* and *Require status checks to pass*. Select `lint`, `test` and
`gate-and-e2e` (they appear in the list after CI has run once). Without this, CI only
*reports* problems. With it, a red pull request cannot be merged.

## 4b. Supply chain: image scan and dependency updates (Phase 11)

**Trivy image scan.** In `gate-and-e2e`, right after the build, each of the three images
is scanned with a pinned scanner (`aquasec/trivy:0.77.0`, run as a container, not a
third-party action).

- The build **fails** on a CRITICAL vulnerability that has a fix available.
- HIGH findings with a fix are **printed** in the log but do not fail the build.

Measured locally on 2026-12-11:

| Image | CRITICAL | HIGH (fix available) | HIGH (no fix yet) |
|---|---|---|---|
| api, dashboard, mlflow (each) | 0 | 11: 9 Debian (glibc, OpenSSL, zstd) + 2 Python (`wheel`, `jaraco.context`, vendored inside setuptools) | 47 |
| `python:3.11-slim` alone (the base) | 0 | the same 11 | 47 |

So **every** finding comes from the official base image. Our own layers add none, and the
base was already the newest `python:3.11-slim` (2026-11-24). The gate was also tested the
other way: on the end-of-life `python:3.7-slim` it found 13 fixable CRITICAL findings and
exited with 1.

Why not fail on HIGH? Most HIGH findings (47) have no fix yet, so failing on them would
block every pull request with nothing to do about it. The 9 fixable Debian ones could be
removed with `apt-get upgrade` in each final stage. That is a trade-off: it makes builds
less reproducible. It is left as a decision for the monthly rescan ([maintenance.md](maintenance.md)).

**Dependabot** ([`.github/dependabot.yml`](../.github/dependabot.yml)) opens weekly pull
requests for:

- pip packages (minor and patch versions grouped into one PR),
- the Dockerfiles' base images,
- GitHub Actions versions.

Every Dependabot PR runs the full CI, including the quality gate and the scan. Merging stays a
human decision. Note: `requirements.txt` is compiled by `pip-compile`, so a Dependabot bump
of one pin does not re-resolve the other pins. Check the PR's CI before merging.

## 5. Known limitations

| Limitation | Effect |
|---|---|
| The gate trains on ~25% of cards | It guards against large regressions only (see table above); the full evaluation in Phase 3 remains the real measurement |
| The dataset comes from Kaggle at CI time (then cached) | If Kaggle changes access rules, the job fails on a cache miss; add `KAGGLE_USERNAME` / `KAGGLE_KEY` repository secrets |
| Windows-compiled lock files patched with `sed` in 3 places (2 Dockerfiles, CI) | A new Windows-only dependency would break the Linux build until added to the rules; a cross-platform lock (e.g. `uv pip compile --universal`) would remove the patching |
| Trivy fails on fixable CRITICAL only | 58 HIGH base-image findings are reported but do not block (§4b) |
| Base image pinned by tag, not digest | A patched `python:3.11-slim` (same tag) only arrives when the build cache is refreshed; Dependabot ignores Python minor/major tag bumps on purpose (the version must match CI and development) |
| Deploying is a separate, optional step | CD's `deploy` job hands over to [`deploy.yml`](../.github/workflows/deploy.yml) once a server is configured ([deployment.md](deployment.md)) |
