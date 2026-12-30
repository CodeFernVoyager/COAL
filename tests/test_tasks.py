import sys

import pytest

from coal import tasks

needs = lambda f: pytest.mark.skipif(not (tasks.DATA / f).exists(), reason="data not downloaded")


@needs("mbpp_test.parquet")
@pytest.mark.parametrize("name", ["humaneval-test", "mbpp-test"])
def test_reference_programs_pass(name):
    items = tasks.questions(name)[:120]
    good = [f"Here it is:\n```python\n{(q.stub + q.solution) if q.stub else q.solution}\n```\nDone." for q in items]
    assert sum(tasks.score(items, good)) >= len(items) - 1                      # one MBPP reference can time out
    assert sum(tasks.score(items[:20], ["```python\ndef f():\n    pass\n```"] * 20)) == 0


@needs("math500.jsonl")
def test_math_scoring():
    items = tasks.questions("math500-test")
    assert sum(tasks.score(items, [q.solution for q in items], need_box=True)) >= 498
    assert sum(tasks.score(items[:100], [items[i + 1].solution for i in range(100)])) <= 3


@needs("gsm8k_test.parquet")
def test_numbers():
    q = [tasks.Item(0, "number", "", "1,234")]
    one = lambda t, box=False: tasks.score(q, [t], box)[0]
    assert one("so \\boxed{1234}") and one("\\boxed{\\$1,234.00}") and one("the answer is 1,234.") and not one("the answer is 1,234.", True)
    assert not one("\\boxed{1234} no, \\boxed{12}") and not one("\\boxed{1234}</think> it is 5")
    a, b = tasks.questions("gsm8k-train:0:1000"), tasks.questions("gsm8k-train:1000:1500")
    assert len(a) == 1000 and len(b) == 1500 and not {x.id for x in a} & {x.id for x in b}


@pytest.mark.skipif(sys.platform != "linux", reason="the resource limits of tasks.passes need Linux")
def test_program_limits():
    assert not tasks.passes("while True: pass", seconds=1)
    assert not tasks.passes("x = bytearray(8 << 30)")
    assert tasks.passes("print(1)")


@needs("math_train.parquet")
def test_math_train_excludes_math500():
    new, test = tasks.questions("math-train"), {q.text.strip() for q in tasks.questions("math500-test")}
    assert len(new) > 11000 and not test & {q.text.strip() for q in new} and len({q.text for q in new}) == len(new)
    some = new[:60]
    assert sum(tasks.score(some, [q.solution for q in some])) >= 58
