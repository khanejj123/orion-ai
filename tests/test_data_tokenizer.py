import torch

from orion.data.synthetic import TokenStream, make_arithmetic_problems, split_problems
from orion.tokenizer.byte_tokenizer import ByteTokenizer
from orion.training.schedule import cosine_with_warmup


def test_byte_tokenizer_roundtrip_unicode() -> None:
    tok = ByteTokenizer()
    s = "∫x² dx = x³/3 + C — déjà vu"
    ids = tok.encode(s, add_bos=True, add_eos=True)
    assert ids[0] == tok.BOS and ids[-1] == tok.EOS
    assert max(ids) < tok.vocab_size
    assert tok.decode(ids) == s
    assert tok.decode(ids, skip_special=False).startswith("<bos>")


def test_arithmetic_problems_correct_unique_deterministic() -> None:
    a = make_arithmetic_problems(500, seed=3)
    assert a == make_arithmetic_problems(500, seed=3)
    assert len(set(a)) == 500
    for line in a:
        lhs, rhs = line.split("=")
        assert eval(lhs) == int(rhs)  # noqa: S307 - trusted, generated input


def test_split_is_disjoint() -> None:
    train, val = split_problems(make_arithmetic_problems(1000), 0.1)
    assert len(val) == 100 and not set(train) & set(val)


def test_token_stream_targets_are_shifted_inputs() -> None:
    stream = TokenStream(list(range(100)), seq_len=10)
    x, y = stream.get_batch(4, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 10)
    torch.testing.assert_close(y, x + 1)


def test_cosine_schedule() -> None:
    assert cosine_with_warmup(0, 1.0, 0.1, 10, 100) == 0.1
    assert cosine_with_warmup(9, 1.0, 0.1, 10, 100) == 1.0
    assert abs(cosine_with_warmup(100, 1.0, 0.1, 10, 100) - 0.1) < 1e-9
    mid = cosine_with_warmup(55, 1.0, 0.1, 10, 100)
    assert abs(mid - 0.55) < 1e-9
