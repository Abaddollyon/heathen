# Security Policy

## Reporting a Vulnerability

Do **not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub Security Advisories on
the repository (or contact the maintainers privately) with:

- Affected Heathen version or git commit hash.
- Steps to reproduce or a minimal proof of concept.
- Potential impact (e.g., credential exposure, arbitrary code execution, path traversal).

We aim to acknowledge reports within 72 hours and coordinate fixes before public disclosure.

## Execution Trust Boundaries

Heathen runs locally with the privileges of the invoking OS user and loads
models, tokenizers, datasets, configuration files, and plugins that you specify.
Treat untrusted model repositories, datasets, configuration files, and third-party
plugins as untrusted code inputs.

### 1. Interactive Python Shell (`enable_shell`)

`enable_shell` defaults to `false`. Enabling `enable_shell = true` (or passing
`--enable-shell`) adds an option to the trial selection menu that opens an
in-context IPython shell with full access to the host environment, filesystem,
and Python process.

- **Never** enable `enable_shell` in shared, multi-tenant, CI, or untrusted sessions.

### 2. External `LLMJudge` Endpoints and Credentials

The `heathen.scorers.llm_judge.LLMJudge` scorer uses Python's standard library
HTTP client (`urllib`) and enforces the following safeguards:

- **HTTPS-only remote credentials**: When `api_key_env` resolves to a non-empty
  token and an `Authorization` header is attached, plaintext `http://` is only
  permitted for loopback hosts (`127.0.0.1`, `localhost`, `::1`). Sending
  credentials over plaintext `http://` to any remote host raises `ValueError`.
- **HTTP redirect rejection**: Judge `POST` requests install a custom
  `_RejectRedirectHandler` that refuses all `3xx` redirects so `Authorization`
  headers and request bodies cannot be forwarded to an unintended target.
  Loopback requests also bypass ambient HTTP proxy environment variables.
- **Runtime-only secret handling**: `api_key_env` validates strictly as an
  environment variable identifier (`^[A-Za-z_][A-Za-z0-9_]*$`), rejecting raw
  API keys pasted into `config.toml`. The secret is read from `os.environ` into
  a local variable during `get_score()`, never stored on the scorer instance,
  and never serialized to `config.toml`, Optuna checkpoints, `reproduce.json`,
  or HTML reports. Any `Bearer ...` token or secret substring is redacted from
  error messages before raising.

Do not paste raw API keys into `config.toml`, `reproduce.json`, or CLI flags.

### 3. Streaming Safetensors Export (`shard_merge`)

When `heathen.export.merge_safetensors_streaming` copies non-weight metadata
assets from a source snapshot into an exported model directory, it enforces:

- **Secret and private file exclusion**: Hidden dotfiles and dot-directories
  (such as `.env`, `.git`), `__pycache__`, private key/certificate/bytecode
  suffixes (`.pem`, `.key`, `.p12`, `.pfx`, `.env`, `.pyc`), exact token names
  (`token`, `token.txt`, `token.json`, `hf_token`, `api_key`, `api_key.txt`,
  `netrc`), and filenames containing `credential`, `secret`, `password`,
  `passwd`, `id_rsa`, `id_ed25519`, or `.env` are excluded.
- **Symlink containment**: Symlinks that resolve outside the snapshot directory
  (and Hugging Face cache `blobs` directory when reading from an HF snapshot)
  or that point to private filenames are excluded rather than copied.
- **Atomic staging**: Writes go to a sibling staging directory and replace the
  output path only after shard header and tensor verification succeeds.
  Symlinked, non-empty, or in-snapshot output paths are rejected.

### 4. Remote Model Code (`trust_remote_code`)

Some Hugging Face repositories ship custom Python modeling or tokenizer files
that require `trust_remote_code=True`. Executing remote modeling code runs
arbitrary Python on your machine.

- Heathen passes `trust_remote_code=None` on initial load so `transformers`
  prompts interactively rather than silently executing remote code, caching your
  approval only in memory for that model ID during the session.
- Before approving `trust_remote_code`, inspect the remote repository's Python
  files and pin a specific `model_commit` in `config.toml` so upstream pushes
  cannot silently swap the executed code on later runs.

### 5. External Plugin Loading

Specifying a filesystem plugin (`path/to/plugin.py:ClassName`) or third-party
import path in `modifiers` or `scorers` executes that Python module directly in
the Heathen process. Only load plugin files from sources you trust and have
inspected.
