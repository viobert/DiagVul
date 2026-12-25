# Contributing

Use an isolated Python environment. Add tests for contract changes, failure paths,
recovery and artifact identity. Default tests must not use network calls, GPUs,
credentials or private results. Keep meaningful fixture data synthetic.

Do not commit generated data, model weights, actual provider/host configuration or
private result packages. `tools/check_release.py` scans tracked/staged content and
reports only file, line and category; it never echoes matching secrets. It is a
release gate, not a guarantee that all semantic privacy risks can be detected.
Review the staged diff before every commit, and review result exports separately.

Commit messages use `[type]: description`, for example `[fix]: reject invalid labels`.
When changing a configuration or a data format, update the corresponding
examples, tests and checksums. Keep the records of completed runs intact.

Source-license changes do not relicense external datasets or model weights.
Preserve third-party notices and document separately downloaded assets.

Build from a clean commit with `python tools/build_release.py --output dist/RELEASE`.
The builder uses a Git archive, excludes local files, compares every installed
source/resource byte against the commit and scans the wheel. Regular installation
from a development checkout is not a substitute for this release procedure.
