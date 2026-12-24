"""
unit tests for torchure/core/placement.py.

run:
    uv run tests/placement.py

plain python, no process group: placement math is purely local.
"""

import torch

from torchure.core.placement import Shard, padded_chunk


def test_value_semantics():
    assert Shard(0) == Shard(0)
    assert Shard(0) != Shard(1)
    assert repr(Shard(2)) == "Shard(2)"
    assert len({Shard(0), Shard(0), Shard(1)}) == 2


def test_negative_dim_rejected():
    # Shard(-1) and Shard(ndim-1) would describe the same layout while hashing
    # differently, silently splitting one placement's identity in two
    for bad in (-1, -2):
        try:
            Shard(bad)
        except AssertionError:
            continue
        raise AssertionError(f"Shard({bad}) should have been rejected")


def test_local_shape():
    assert Shard(0).local_shape((8, 3), 4) == (2, 3)
    assert Shard(1).local_shape((3, 8), 2) == (3, 4)

    # uneven splits: assert, never pad, never silently truncate
    try:
        Shard(0).local_shape((7, 3), 2)
    except AssertionError as e:
        assert "not divisible" in str(e), f"unhelpful message: {e}"
        return
    raise AssertionError("indivisible shard should have raised")


def test_local_slice():
    s = Shard(0)
    x = torch.arange(12).reshape(6, 2)
    assert torch.equal(s.local_slice(x, 3, 0), x[0:2])
    assert torch.equal(s.local_slice(x, 3, 1), x[2:4])
    assert torch.equal(s.local_slice(x, 3, 2), x[4:6])

    # concatenating every rank's slice in coordinate order rebuilds the whole
    # tensor -- this is the invariant all_gather(gather_dim=0) relies on
    rebuilt = torch.cat([s.local_slice(x, 3, c) for c in range(3)], dim=0)
    assert torch.equal(rebuilt, x)

    y = torch.arange(12).reshape(2, 6)
    assert torch.equal(Shard(1).local_slice(y, 2, 1), y[:, 3:6])

    # a slice is a VIEW: callers that want to own the storage must clone
    assert s.local_slice(x, 3, 0)._base is not None

    try:
        s.local_slice(x, 3, 3)  # coord out of range
    except AssertionError:
        pass
    else:
        raise AssertionError("out-of-range coordinate should have raised")


def test_padded_chunk():
    # even division matches Shard
    assert [padded_chunk(8, 4, c) for c in range(4)] == [
        (2, 0, 2), (2, 2, 2), (2, 4, 2), (2, 6, 2),
    ]
    # uneven: trailing rank gets fewer valid rows
    assert [padded_chunk(7, 3, c) for c in range(3)] == [
        (3, 0, 3), (3, 3, 3), (3, 6, 1),
    ]
    # fewer rows than ranks: trailing ranks own zero valid rows
    assert [padded_chunk(5, 4, c) for c in range(4)] == [
        (2, 0, 2), (2, 2, 2), (2, 4, 1), (2, 5, 0),
    ]
    try:
        padded_chunk(8, 4, 4)
    except AssertionError:
        pass
    else:
        raise AssertionError("out-of-range coord should have raised")


TESTS = [
    test_value_semantics,
    test_negative_dim_rejected,
    test_local_shape,
    test_local_slice,
    test_padded_chunk,
]


if __name__ == "__main__":
    failed = []
    for test in TESTS:
        try:
            test()
            print(f"[{test.__name__}] PASS")
        except AssertionError as e:
            print(f"[{test.__name__}] FAIL: {e}")
            failed.append(test.__name__)
        except Exception as e:  # noqa: BLE001
            print(f"[{test.__name__}] ERROR: {type(e).__name__}: {e}")
            failed.append(test.__name__)
    raise SystemExit(1 if failed else 0)
