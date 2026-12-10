import pytest

pytestmark = pytest.mark.integration


def test_base_checkpoint_scores_identically_twice() -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from abm_replay.checkpoints import load_checkpoints
    from abm_replay.smoke import CANDIDATES, PROMPT, score

    checkpoint = load_checkpoints()["base"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        checkpoint.repo, revision=checkpoint.revision
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        checkpoint.repo, revision=checkpoint.revision, dtype=torch.float32
    ).eval()
    torch.set_num_threads(4)

    first = score(model, tokenizer, PROMPT, CANDIDATES)
    second = score(model, tokenizer, PROMPT, CANDIDATES)

    assert first == second
    assert all(value < 0 for value in first)
