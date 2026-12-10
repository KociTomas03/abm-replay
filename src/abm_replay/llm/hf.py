"""Scorer backed by a Hugging Face causal language model."""

from collections.abc import Callable, Mapping, Sequence

import torch
import transformers

from abm_replay.checkpoints import Checkpoint
from abm_replay.llm.scorer import is_prefix_free, make_distribution
from abm_replay.llm.types import ScoreRequest, ScoreResult

Encode = Callable[[str], list[int]]
Row = tuple[list[int], list[int]]


class HFScorer:
    """Scores candidates by the log-probability of their tokens after the prompt.

    Prompt, candidate and terminator are tokenised separately and concatenated, so
    no token merges across their boundaries; a candidate carries its own leading
    space. One forward pass over prompt + candidate + terminator gives both scores:
    raw sums the candidate's tokens, terminated adds the terminator's.

    `score` runs one sequence per forward pass. `score_many` puts up to `batch_size`
    sequences into one padded forward pass; results can differ from `score` in the
    last bits, so `batch_size` is part of every result's metadata.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        encode: Encode,
        metadata: Mapping[str, str],
        batch_size: int = 16,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._model = model.eval()
        self._encode = encode
        self.batch_size = batch_size
        self.metadata = {"scorer": "hf", "threads": str(torch.get_num_threads()), **metadata}

    @classmethod
    def from_checkpoint(
        cls, checkpoint: Checkpoint, threads: int = 4, batch_size: int = 16
    ) -> "HFScorer":
        torch.use_deterministic_algorithms(True)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            checkpoint.repo, revision=checkpoint.revision
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(
            checkpoint.repo, revision=checkpoint.revision, dtype=torch.float32
        )
        scorer = cls(
            model,
            lambda text: tokenizer(text, add_special_tokens=False).input_ids,
            {
                "checkpoint": checkpoint.name,
                "repo": checkpoint.repo,
                "revision": checkpoint.revision,
                "dtype": "float32",
                "torch": torch.__version__,
                "transformers": transformers.__version__,
            },
            batch_size=batch_size,
        )
        scorer.set_threads(threads)
        return scorer

    def set_threads(self, threads: int) -> None:
        torch.set_num_threads(threads)
        self.metadata["threads"] = str(threads)

    def score(self, request: ScoreRequest) -> ScoreResult:
        return self._score([request], batch_size=1)[0]

    def score_many(self, requests: Sequence[ScoreRequest]) -> list[ScoreResult]:
        return self._score(requests, self.batch_size)

    def _score(self, requests: Sequence[ScoreRequest], batch_size: int) -> list[ScoreResult]:
        prepared = [self._prepare(r) for r in requests]
        sequences = [(p, ids + t) for p, candidates, t in prepared for ids in candidates]
        token_logprobs = iter(self._continuation_logprobs(sequences, batch_size))
        metadata = {**self.metadata, "batch_size": str(batch_size)}

        results = []
        for request, (_, candidate_ids, terminator_ids) in zip(requests, prepared, strict=True):
            raw, terminated = [], []
            for ids in candidate_ids:
                values = next(token_logprobs)
                raw.append(sum(values[: len(ids)]))
                terminated.append(sum(values))
            results.append(
                ScoreResult(
                    request=request,
                    raw=make_distribution(request.candidates, raw),
                    terminated=(
                        make_distribution(request.candidates, terminated)
                        if terminator_ids
                        else None
                    ),
                    prefix_free=is_prefix_free(candidate_ids),
                    metadata=metadata,
                )
            )
        return results

    def _prepare(self, request: ScoreRequest) -> tuple[list[int], list[list[int]], list[int]]:
        prompt_ids = self._encode(request.prompt)
        if not prompt_ids:
            raise ValueError("the prompt must encode to at least one token")
        candidate_ids = [self._encode(c) for c in request.candidates]
        if not all(candidate_ids):
            raise ValueError("every candidate must encode to at least one token")
        terminator_ids = self._encode(request.terminator) if request.terminator else []
        return prompt_ids, candidate_ids, terminator_ids

    def _continuation_logprobs(
        self, sequences: Sequence[Row], batch_size: int
    ) -> list[list[float]]:
        """log P(token | everything before it) for each continuation token of each sequence.

        Rows are right-padded; the attention mask is passed only when a batch actually
        contains padding, so an unpadded forward pass is the same call as unbatched.
        """
        out = []
        for start in range(0, len(sequences), batch_size):
            chunk = sequences[start : start + batch_size]
            rows = [prompt + continuation for prompt, continuation in chunk]
            width = max(len(row) for row in rows)
            input_ids = torch.zeros((len(rows), width), dtype=torch.long)
            mask = torch.zeros((len(rows), width), dtype=torch.long)
            for i, row in enumerate(rows):
                input_ids[i, : len(row)] = torch.tensor(row)
                mask[i, : len(row)] = 1
            kwargs = {"attention_mask": mask} if bool((mask == 0).any()) else {}
            with torch.inference_mode():
                logits = self._model(input_ids, **kwargs).logits
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            for i, (prompt, continuation) in enumerate(chunk):
                first = len(prompt) - 1
                out.append(
                    [log_probs[i, first + j, token].item() for j, token in enumerate(continuation)]
                )
        return out
