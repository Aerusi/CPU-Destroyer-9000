# Model safety

Malicious models on Hugging Face are overwhelmingly pickle files (`.bin`/`.pt`) that execute code on load, or
typosquatted repos that ship loader scripts. The app defends against both:

- **Allowlist only**: just the official `openai/whisper-*` repos and the official `Wespeaker/` speaker model are
  hard-coded; arbitrary repo names are rejected.
- **Pinned commits**: each model is fetched from an exact git revision, never `main`.
- **No executable formats**: only `model.safetensors`, `config.json`, `tokenizer.json` are downloaded. No pickle
  files, no repository code is ever executed.
- **Pinned SHA-256 + size** for every file, checked during download and again on every launch; mismatching files are
  deleted / refused (`cpu-destroyer-9000 models` shows the integrity status).
- **Structural safetensors validation**: the header must be a pure tensor table with allowed dtypes whose data ranges
  tile the file exactly — no hidden trailing payloads.
- **ONNX checks** (speaker model): loaded from memory by tract (pure Rust, no Python/onnxruntime, no archive
  extraction) and refused if it references any external data file — the vector behind known ONNX path-traversal CVEs.
- **HTTPS only** (Windows native TLS).
- Transcribed text is treated as data: control/escape characters are stripped before printing or saving.

Cross-checks done before pinning: Hugging Face's malware/pickle scanner (every pinned file "safe"; `small.en` was left
out because its scan was still queued); the repos' public discussion threads (no security reports); the WeSpeaker
project's GitHub docs link to exactly the pinned repo, and an independent mirror (`openspeech/wespeaker-models`) holds a
byte-identical ONNX file; the safetensors format itself was audited by Trail of Bits (no code-execution path found).
