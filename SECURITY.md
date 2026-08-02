# Security Policy

## Scope

Wattr RL Control Lab is a local research benchmark, not a network service or production control
system. Security support covers the public code and release artifacts in this repository.

The following are especially in scope:

- arbitrary code execution through model/config/result loading;
- path traversal or unintended overwrite in artifact generation;
- dependency or CI workflow vulnerabilities;
- exposure of credentials or private material in repository history, logs, or generated assets;
- evaluator behaviour that silently executes training or external commands;
- reproducibility scripts that make unexpected network or system changes.

Model quality, reward design, or a low benchmark score is normally a correctness issue rather than a
security vulnerability. Unsafe use on physical equipment is explicitly unsupported.

## Supported versions

| Version | Supported |
|---|---|
| Latest commit on the default branch | Yes |
| Latest tagged `0.1.x` release, if published | Yes |
| Older commits, forks, or modified checkpoints | Best effort |

## Report a vulnerability privately

Do not open a public issue for a suspected vulnerability, credential, or accidental disclosure.

1. Use GitHub’s **Report a vulnerability** / private security advisory feature for this repository,
   if enabled.
2. If private reporting is unavailable, contact the repository owner through the private contact
   method shown on their GitHub profile or the challenge platform.
3. Include the affected revision, minimal reproduction, impact, and suggested mitigation.
4. Do not attach unrelated logs, credentials, private code, or customer material.

The maintainer should acknowledge a valid report as soon as practical, coordinate a fix and release,
and credit the reporter if requested. No fixed response-time SLA is promised for this challenge
artifact.

## Safe-use guidance

### Checkpoints

Treat model files from untrusted sources as potentially executable. Serialization formats used by
ML frameworks may reconstruct Python objects. Load only checkpoints generated from a trusted copy
of this repository, prefer safe/weights-only loading modes where supported, and never evaluate an
untrusted checkpoint on a machine containing secrets.

### Configs and result files

Configs and results are input. Validate schemas, scenario names, numeric bounds, and output paths.
Run untrusted forks in an isolated environment with a disposable working directory and no cloud
credentials. Review scripts before granting access to arbitrary filesystem locations.

### Dependencies

Use the fully pinned environment and install into a virtual environment. Review dependency changes,
avoid elevated privileges, and update CI actions or package pins only through reviewed pull
requests.

### Secrets

The benchmark requires no API key, private repository, production endpoint, or cloud credential.
Do not add secrets to configs, `.env` files, tests, artifacts, screenshots, or CI logs. If a real
credential is committed, revoke it immediately; deleting the visible file does not remove it from
Git history.

### Network behaviour

After dependencies are installed, training and evaluation should operate locally without network
access. A future change that introduces telemetry, downloads, or remote execution must be opt-in,
documented, and reviewed as a scope change.

## Operational limitations

- This software is not designed, validated, or secured for physical control.
- Robustness scenarios are benchmark perturbations, not a safety analysis.
- Resource limits matter: malformed configs can request excessive steps, memory, or output.
- Cross-platform numerical differences are expected and are not by themselves vulnerabilities.
- Demo assets may expose local usernames, paths, or other windows if recorded carelessly; follow
  `docs/DISCLOSURE_BOUNDARY.md`.

## Disclosure incident procedure

If private or sensitive material enters a commit:

1. stop pushes and public sharing;
2. notify the repository owner privately without repeating the material;
3. revoke any affected credential;
4. identify every branch, tag, fork, action log, release, and artifact containing it;
5. rewrite or purge history using an appropriate reviewed process;
6. rotate derived secrets and document the incident privately;
7. resume publication only after verifying the public clone.

Do not rely on a follow-up commit that merely deletes the file.
