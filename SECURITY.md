# Security

This research implementation uses an unauthenticated MessagePack TCP protocol.
Run it only among trusted peers on an isolated network, or behind an
authenticated encrypted transport. Do not expose the service to the Internet.
Configuration can choose a bind address and port. The examples bind locally.

Model weights are loaded from local paths. Workload gold execution uses a
restricted child process on Linux and fails if its syscall filter is unavailable.
Checkpoint files and workload inputs are trusted local artifacts.

For a vulnerability, use private vulnerability reporting on the repository's
Security tab if enabled. Otherwise contact a maintainer privately before posting
details. No credentials, private workload content, or deployment addresses are
needed in a public issue.
