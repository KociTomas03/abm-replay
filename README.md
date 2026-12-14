# abm-replay

A simulation engine for agent-based models whose agents are driven by large language models, built so that every run can be replayed exactly.

Instead of letting the model sample free text, the engine asks it for a probability distribution over an agent's possible actions, stores that distribution, and does the random sampling itself with a recorded seed. Given the stored distributions and the seed, any run replays bit for bit, and repeated runs over the same agent states need no new model calls.

This is the implementation part of a master's thesis. It is at an early stage: only the project skeleton exists so far.

## Planned scope

- Model adapter that scores a fixed set of candidate actions by log-probability (OLMo 2 1B, CPU).
- Cache and exact replay of action distributions, with a manifest per run.
- Seeded sampler, scheduler and one agent interface shared by LLM and rule-based agents.
- Case study: the naming game, compared with its rule-based version, across the base, SFT and Instruct checkpoints of OLMo 2 1B.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```sh
uv sync                 # create .venv and install dependencies
uv run ruff check .     # lint
uv run ruff format .    # format
uv run pytest           # unit tests (no models needed)
```

The language-model dependencies (PyTorch CPU build, transformers) are an optional extra: `uv sync --extra llm`.

## Docker

The CPU image pins its base images by digest and installs exactly what `uv.lock` lists.

```sh
docker compose build             # build abm-replay:dev
docker compose run --rm dev      # print package and torch versions
docker compose run --rm dev bash # shell; ./src and ./tests are mounted live
```

Model weights are stored in the `hf-cache` volume, so they are downloaded once.

## Models

Checkpoints are pinned to exact Hugging Face commits in [`src/abm_replay/checkpoints.toml`](src/abm_replay/checkpoints.toml): the OLMo 2 1B base, SFT, DPO and Instruct models.

```sh
docker compose run --rm dev python -m abm_replay.download        # base, sft, instruct (~12 GB)
docker compose run --rm dev python -m abm_replay.download dpo    # add the DPO checkpoint
docker compose run --rm smoke                                     # score two names per checkpoint, twice
docker compose run --rm dev python -m abm_replay.llm.probe        # determinism: repeats, batching, threads
docker compose run --rm dev pytest -m integration                 # model-dependent tests
```

## Naming game from policy tables

A policy table holds the model's choice probabilities for every memory state, so populations can be simulated without the model.

```sh
docker compose run --rm dev python -m abm_replay.policy build --checkpoint instruct7b --memory 2
docker compose run --rm dev python -m abm_replay.policy export --checkpoint instruct7b --memory 2 --out runs/table.csv
uv run python -m abm_replay.verdict --out runs/game runs/table.csv   # simulate and apply the criteria
```

The simulation core is split into `agents` (act, update), `scenarios` (one interaction, termination, metrics), `network` (complete, ring, small world) and `scheduler` (the seeded step loop and event log). `game` also takes `--network` and `--committed K`.

The classic minimal naming game is in `minimal`, with its rules and reproduction check in [`docs/specs/minimal-naming-game.md`](docs/specs/minimal-naming-game.md).

## Provenance

`policy build`, `game` and `verdict` write a run manifest (schema: [`manifest.schema.json`](src/abm_replay/manifest.schema.json)) and refuse to run while `src/`, `pyproject.toml` or `uv.lock` differ from the last commit; `--allow-dirty` overrides this and is recorded in the manifest.

## License

MIT, see [LICENSE](LICENSE).
