# Changelog

## [Unreleased]

### Fixed

- RabbitMQ process ranks now retain the first registered value, including zero;
  later mismatches warn instead of changing the rank (F-30).
- Concurrent RabbitMQ publishers now use unique 64-bit message tags for queue
  and acknowledgment tracking (F-11).
- C++ RabbitMQ messages now own their host buffers and transfer them safely to
  queued publishers, preventing leaks and double frees (D-16).
- Configured surrogate models now report load failures through catchable
  exceptions. Torch-disabled builds accept configured model paths, warn when
  an executor uses one, and run physics; warnings now appear by default.
- Invalid filesystem database paths now raise catchable exceptions while
  preserving the previous valid configuration for recovery.
- The RabbitMQ test consumer now creates non-durable AMS queues and replaces
  stale durable queues, preventing startup-order conflicts with AMS.
- Torch-enabled CMake package exports now resolve `AMS::TorchInterop`
  dependencies for downstream shared and static builds.
- Torch-disabled `AMSExecute` calls now preserve configured tensor and graph
  workflow storage when falling back to physics.

### Added

- JSON-backed storage now accepts AMSTensor directly, including strided and
  accelerator-resident tensors, and works in builds without Torch.
- JSON-backed storage can emit binary tensor files in rank-qualified case
  directories or self-contained base64 manifests, with a separate manifest for
  each domain and rank (#205).

### Changed

- **Breaking:** RabbitMQ producers, workflow readers, and binary tools now use only the v2 format with explicit float32/float64 dtypes and 64-bit MPI ranks; stop producers, drain legacy messages with old readers, and upgrade both sides together (F-12).
- C++ serialization now requires a little-endian host and caller-supplied UTF-8 domain names; Python readers continue validating UTF-8 (F-12).
- Python serialization helpers now live in `ams.serialization`; `ams.rmq.AMSMessage` remains available (F-12).

- `AMSGetAllocatorName` now returns an owning `std::string` instead of `const char*`, keeping returned names valid after allocator replacement; callers must rebuild and use the new return type.
- Workflow environments can now use active system Flux Python bindings instead
  of installing `flux-python` through default AMS Python dependencies.
- Added `AMS_INSTALL_FLUX_PYTHON` so non-system workflow builds can opt into
  installing the `flux-python` optional dependency through CMake.
