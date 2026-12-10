"""Scorer backed by a Hugging Face causal language model."""

from collections.abc import Callable, Mapping, Sequence

import torch
import transformers

from abm_replay.checkpoints import Checkpoint
from abm_replay.llm.scorer import is_prefix_free, make_distribution
from abm_replay.llm.types import ScoreRequest, ScoreResult

Encode = Callable[[str], list[int]]


class HFScorer:
    """Scores candidates by the log-probability of their tokens after the prompt.

    Prompt, candidate and terminator are tokenised separately and concatenated, so
    no token merges across their boundaries; a candidate carries its own leading
    space. One forward pass over prompt + candidate + terminator gives both scores:
    raw sums the candidate's tokens, terminated adds the terminator's.
    """

    def __init__(self, model: torch.nn.Module, encode: Encode, metadata: Mapping[str, str]) -> None:
        self._model = model.eval()
        self._encode = encode
        self.metadata = {"scorer": "hf", **metadata}

    @classmethod
    def from_checkpoint(cls, checkpoint: Checkpoint, threads: int = 4) -> "HFScorer":
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            checkpoint.repo, revision=checkpoint.revision
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(
            checkpoint.repo, revision=checkpoint.revision, dtype=torch.float32
        )
        return cls(
            model,
            lambda text: tokenizer(text, add_special_tokens=False).input_ids,
            {
                "checkpoint": checkpoint.name,
                "repo": checkpoint.repo,
                "revision": checkpoint.revision,
                "dtype": "float32",
                "threads": str(threads),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
            },
        )

    def score(self, request: ScoreRequest) -> ScoreResult:
        prompt_ids = self._encode(request.prompt)
        if not prompt_ids:
            raise ValueError("the prompt must encode to at least one token")
        candidate_ids = [self._encode(c) for c in request.candidates]
        terminator_ids = self._encode(request.terminator) if request.terminator else []

        raw, terminated = [], []
        for ids in candidate_ids:
            token_logprobs = self._continuation_logprobs(prompt_ids, ids + terminator_ids)
            raw.append(sum(token_logprobs[: len(ids)]))
            terminated.append(sum(token_logprobs))

        return ScoreResult(
            request=request,
            raw=make_distribution(request.candidates, raw),
            terminated=(
                make_distribution(request.candidates, terminated) if terminator_ids else None
            ),
            prefix_free=is_prefix_free(candidate_ids),
            metadata=self.metadata,
        )

    def score_many(self, requests: Sequence[ScoreRequest]) -> list[ScoreResult]:
        return [self.score(r) for r in requests]

    def _continuation_logprobs(self, prompt_ids: list[int], continuation: list[int]) -> list[float]:
        """log P(token | everything before it) for each continuation token."""
        if not continuation:
            raise ValueError("every candidate must encode to at least one token")
        input_ids = torch.tensor([prompt_ids + continuation])
        with torch.inference_mode():
            logits = self._model(input_ids).logits[0]
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        start = len(prompt_ids) - 1
        return [log_probs[start + i, token].item() for i, token in enumerate(continuation)]
