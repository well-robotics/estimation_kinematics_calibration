# official_inekf.npz

The output of the official invariant EKF (RossHartley/invariant-ekf, branch devel at 016df59, RightInvariant error)
on a synthetic log of Hartley's model, made by CAEKF's `tests/golden/make_official_golden.py` and
`tests/golden/official_driver.cpp` (CAEKF commit 0467ad2f3cc0a67b1657b85c769eb85d4a7e1101).

- sha256 `c7ad50818ee810f5118314147e75d1dad75b37262c9a29446fe056d4a3f16c51`, copied on 2026-10-31 from CAEKF at
  f1ebb61 (`git show f1ebb61:tests/golden/official_inekf.npz` gives the same bytes).
- Inputs: `make_hartley(200, seed 2, trot, dropouts 2, flags 2, stale 0.03)`; events from `contact_events(k0=0)`.
- It pins the official process noise (`process_noise: official`), not the exact one.
- It cannot be regenerated here: the official C++ code is not on this machine. The two generator scripts are not copied,
  because they import caekf; `tests/estimators/test_golden.py` checks that this repository's generator reproduces the
  file's inputs instead.
