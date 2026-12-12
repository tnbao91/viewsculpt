"""Vary only the hidden floor of the slot. Count changed RGBA pixels."""

import numpy as np
from crease_cases import fixture
from freeform import verify
from sweep_probe import names, photo

if __name__ == "__main__":
    a = fixture("steps")
    for shift in [-5, 3, 6]:
        b = fixture("steps", slot_shift=shift)
        print(shift, verify(b, None))
        for k in [*names, 37, 65]:
            p, q = [np.array(photo(*m.render(k, 192))).astype(int) for m in (a, b)]
            print(
                k,
                np.any(p != q, 2).sum(),
                (p[:, :, 3] != q[:, :, 3]).sum(),
                abs(p - q).max(),
                abs(p - q).sum(),
            )
            if k in names:
                assert np.array_equal(p, q)
            else:
                assert np.any(p != q)
