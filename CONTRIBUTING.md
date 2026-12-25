# Contributing

Use Python 3.12 and a virtual environment. For CPU development, install a CPU
build of PyTorch 2.6 and run `pip install -c requirements/cpu-constraints.txt -e '.[test,plots]'` from the repository
root. Install `pre-commit` and run `pre-commit install` to enable the hooks.

Run `./format.sh`, `python tools/check_release.py`, and
`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest` before proposing a change.
The tests use random small models and synthetic inputs. No weights or datasets
are downloaded. Keep numerical regression fixtures and acknowledgment checks
when changing the engine, protocol, or scheduler. Explain numerical differences
and include a minimal reproducer.

Submit changes through a pull request. Do not include private deployment
configuration, credentials, model weights, dataset text, or raw execution logs.
Contributions are provided under Apache-2.0. Third-party code needs a compatible
license and attribution. Algorithm citations do not grant code permissions.
