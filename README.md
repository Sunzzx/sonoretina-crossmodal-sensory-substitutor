# sonoretina

Crossmodal neuro-sensory substitution engine: visual and depth signals mapped to tonotopic audio and vibrotactile mechanoreceptor encodings.

## Features

- Retinal / depth preprocessing pipeline
- Tonotopic frequency-space audio encoding
- Vibrotactile (mechanoreceptor-style) channel encoding
- Invariance and pipeline regression tests

## Install

```bash
uv sync --extra dev
# or
pip install -e ".[dev]"
```

## CLI

```bash
sonoretina --help
```

## Tests

```bash
uv run pytest -q
# or
PYTHONPATH=src pytest -q
```

## License

MIT
