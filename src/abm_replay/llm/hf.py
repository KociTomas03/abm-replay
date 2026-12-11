"""Scorer backed by a Hugging Face causal language model."""

from collections.abc import Callable, Mapping, Sequence

import torch
import transformers

from abm_replay.checkpoints import Checkpoint
from abm_replay.llm.scorer import is_prefix_free, make_distribution
from abm_replay.llm.types import ScoreRequest, ScoreResult

Encode = Callable[[str], list[int]]
Row = tuple[list[int], list[int], torch.Tensor | None]


class HFScorer:
    """Scores candidates by the log-probability of their tokens after the prompt.

    Prompt and candidate are tokenised separately and concatenated, so no token merges
    across the boundary; a candidate carries its own leading space. One forward pass over
    prompt + candidate gives both scores: raw sums the candidate's tokens; terminated adds
    the probability that the next token's text starts with the terminator character.

    The terminator is matched on characters, not on one token id, because models merge it
    with what follows (after an answer OLMo writes "'," far more often than "'").

    `score` runs one sequence per forward pass. `score_many` puts up to `batch_size`
    sequences into one padded forward pass; results can differ from `score` in the
    last bits, so `batch_size` is part of every result's metadata.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        encode: Encode,
        metadata: Mapping[str, str],
        vocab: Sequence[str],
        batch_size: int = 16,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._model = model.eval()
        self._encode = encode
        self._vocab = list(vocab)
        self._terminator_ids: dict[str, torch.Tensor] = {}
        self.batch_size = batch_size
        self.metadata = {"scorer": "hf", "threads": str(torch.get_num_threads()), **metadata}

    @classmethod
    def from_checkpoint(
        cls, checkpoint: Checkpoint, threads: int = 8, batch_size: int = 16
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
            vocab=tokenizer.batch_decode([[i] for i in range(len(tokenizer))]),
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
        sequences = [
            (prompt, ids, terminator)
            for prompt, candidates, terminator in prepared
            for ids in candidates
        ]
        scored = iter(self._continuation_logprobs(sequences, batch_size))
        metadata = {**self.metadata, "batch_size": str(batch_size)}

        results = []
        for request, (_, candidate_ids, terminator) in zip(requests, prepared, strict=True):
            raw, terminated = [], []
            for _ in candidate_ids:
                token_logprobs, terminator_logprob = next(scored)
                raw.append(sum(token_logprobs))
                if terminator_logprob is not None:
                    terminated.append(raw[-1] + terminator_logprob)
            results.append(
                ScoreResult(
                    request=request,
                    raw=make_distribution(request.candidates, raw),
                    terminated=(
                        make_distribution(request.candidates, terminated)
                        if terminator is not None
                        else None
                    ),
                    prefix_free=is_prefix_free(candidate_ids),
                    metadata=metadata,
                )
            )
        return results

    def _prepare(
        self, request: ScoreRequest
    ) -> tuple[list[int], list[list[int]], torch.Tensor | None]:
        prompt_ids = self._encode(request.prompt)
        if not prompt_ids:
            raise ValueError("the prompt must encode to at least one token")
        candidate_ids = [self._encode(c) for c in request.candidates]
        if not all(candidate_ids):
            raise ValueError("every candidate must encode to at least one token")
        terminator = None
        if request.terminator is not None:
            terminator = self._tokens_starting_with(request.terminator)
        return prompt_ids, candidate_ids, terminator

    def _tokens_starting_with(self, terminator: str) -> torch.Tensor:
        if len(terminator) != 1:
            raise ValueError(f"the terminator must be a single character: {terminator!r}")
        if terminator not in self._terminator_ids:
            ids = [i for i, text in enumerate(self._vocab) if text.startswith(terminator)]
            if not ids:
                raise ValueError(f"no token starts with {terminator!r}")
            self._terminator_ids[terminator] = torch.tensor(ids)
        return self._terminator_ids[terminator]

    def _continuation_logprobs(
        self, sequences: Sequence[Row], batch_size: int
    ) -> list[tuple[list[float], float | None]]:
        """Per sequence: log P(token | everything before it) for each continuation token,
        and the log-probability that the next token is one of the terminator tokens.

        Rows are right-padded; the attention mask is passed only when a batch actually
        contains padding, so an unpadded forward pass is the same call as unbatched.
        """
        out = []
        for start in range(0, len(sequences), batch_size):
            chunk = sequences[start : start + batch_size]
            rows = [prompt + continuation for prompt, continuation, _ in chunk]
            width = max(len(row) for row in rows)
            input_ids = torch.zeros((len(rows), width), dtype=torch.long)
            mask = torch.zeros((len(rows), width), dtype=torch.long)
            for i, row in enumerate(rows):
                input_ids[i, : len(row)] = torch.tensor(row)
                mask[i, : len(row)] = 1
            kwargs = {"attention_mask": mask} if bool((mask == 0).any()) else {}
            with torch.inference_mode():
                logits = self._model(input_ids, **kwargs).logits
            for i, (prompt, continuation, terminator) in enumerate(chunk):
                first = len(prompt) - 1
                last = len(prompt) + len(continuation) - 1
                log_probs = torch.log_softmax(logits[i, first : last + 1].float(), dim=-1)
                token_logprobs = [
                    log_probs[j, token].item() for j, token in enumerate(continuation)
                ]
                terminator_logprob = None
                if terminator is not None:
                    terminator_logprob = torch.logsumexp(log_probs[-1, terminator], 0).item()
                out.append((token_logprobs, terminator_logprob))
            del logits
        return out
