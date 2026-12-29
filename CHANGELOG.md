# Changelog

## [0.3.0](https://github.com/OpenDriveX/behavior-benchX/compare/v0.2.0...v0.3.0) (2026-12-29)


### Features

* **training,eval:** add Safetensors shared-alias loading, hardened Trackio telemetry, SMART Accelerate, opt-in PEFT/CE Kernels, and custom-model eval acceleration ([248920e](https://github.com/OpenDriveX/behavior-benchX/commit/248920ed036464203b998cf7eb1b3c40f1740879))


### Bug Fixes

* **eval,wosac,prediction:** fix PuffeRL no_sync, CUDA pinned-mem races, multi-map WOSAC scenario_id collisions, heading cleaning parity, and 199 verified invariants ([248920e](https://github.com/OpenDriveX/behavior-benchX/commit/248920ed036464203b998cf7eb1b3c40f1740879))


### Performance Improvements

* **cuda,drive:** fuse SMART autoregressive rollout, full-GPU WOSAC reduction, and AVX-512 Drive/WOSAC CPU paths ([248920e](https://github.com/OpenDriveX/behavior-benchX/commit/248920ed036464203b998cf7eb1b3c40f1740879))


### Documentation

* **benchmarks:** refresh transparent speed card and exclusive-hardware Interactive1k/Random1k community benchmark report ([248920e](https://github.com/OpenDriveX/behavior-benchX/commit/248920ed036464203b998cf7eb1b3c40f1740879))


### Build System & Dependencies

* **deps,ci:** harden release workflow and upgrade nuplan-devkitX&gt;=0.3.0 in uv.lock ([248920e](https://github.com/OpenDriveX/behavior-benchX/commit/248920ed036464203b998cf7eb1b3c40f1740879))

## [0.2.0](https://github.com/OpenDriveX/behavior-benchX/compare/v0.1.0...v0.2.0) (2026-12-20)


### Features

* **config:** add hardware-adaptive conservative ceilings with manual overrides ([6e6d2f5](https://github.com/OpenDriveX/behavior-benchX/commit/6e6d2f59478ff766eb195635ba4a64064d658db4))
* **typing:** add PEP 561 py.typed marker, cross-platform PR CI, and SHA-pinned Actions ([#2](https://github.com/OpenDriveX/behavior-benchX/issues/2)) ([e40cee4](https://github.com/OpenDriveX/behavior-benchX/commit/e40cee416a28a83bc7a924a0319e627da82efea5))


### Bug Fixes

* **eval,mp:** eliminate non-finite std RuntimeWarning and ensure clean Pool/Multiprocessing shutdown ([604b238](https://github.com/OpenDriveX/behavior-benchX/commit/604b2389dbc38f51a428510bf80443bad9469e21))
* **eval:** harden WOSAC/Drive/IO bounds checks, TTC ties, and SMART map cache ([b89cdd1](https://github.com/OpenDriveX/behavior-benchX/commit/b89cdd1b3abb3ab4be8040ecb79a0689e62e2a5a))
* **hardware:** halve SMART OOM from actual chunk length and align eval RAM budget ([394ecb5](https://github.com/OpenDriveX/behavior-benchX/commit/394ecb514a60362a4d6e386844b96fd23825caca))
* **hardware:** resolve WOSAC is_vehicle broadcast, worker alignment, and override validation ([2c66ed0](https://github.com/OpenDriveX/behavior-benchX/commit/2c66ed04951fbfe30c12e5ec4a9399f241fa2e57))
* **r11:** harden C++ op validation, map KD-tree NaN/Inf, WOSAC cycle tolerance, and PDM fast-path guards ([ac68159](https://github.com/OpenDriveX/behavior-benchX/commit/ac68159c1b3e46d1873de2ce9b4ed59d6465418a))
* **r12:** resolve all 6 adversarial blocking bugs and 4 minor findings ([4ada5b5](https://github.com/OpenDriveX/behavior-benchX/commit/4ada5b5f16b262b99f7911a4bcabcb3b325f25c8))
* **smart,wosac,drive,mp:** harden SMART SIMD bounds/weight packing, WOSAC guards, vector stop flag, and map ctime ([5ef7c20](https://github.com/OpenDriveX/behavior-benchX/commit/5ef7c2027f108fba57bfb1abc1b2f226e6dd636a))


### Performance Improvements

* **drive,pdm:** accelerate GOAL_GENERATE_NEW PDM fast paths, CellMeta25, route AABBs, and map cache ([1d0470b](https://github.com/OpenDriveX/behavior-benchX/commit/1d0470b07274325a5c8ee592090c15c7de596d1b))
* **drive:** accelerate C simulator hot paths and PDM rollouts ([21c971f](https://github.com/OpenDriveX/behavior-benchX/commit/21c971f128063444ac514ec57752fd1b0178cd2d))
* **drive:** extend PackedIdmSoA fast path to static IDM background traffic ([e9a9744](https://github.com/OpenDriveX/behavior-benchX/commit/e9a97448aa6fcb8167a0fe115c82368dfa192515))
* eliminate spawn/IPC bottlenecks across Evaluator, WOSAC, and SMART prep ([97309d7](https://github.com/OpenDriveX/behavior-benchX/commit/97309d7c304588c1d881814af5d79cfca461484e))
* **eval:** optimize BehaviorBench evaluator loop, collision classifier, and SMART wrappers ([772b67c](https://github.com/OpenDriveX/behavior-benchX/commit/772b67c9b4b9e3205f45dda2db942de710739e79))
* **hardware:** calibrate SMART VRAM, CPU worker caps, RAM model, and zero-torch probing ([eea114d](https://github.com/OpenDriveX/behavior-benchX/commit/eea114dab2a831ed1cfdaa8c998f9d7d89af8981))
* **io:** accelerate WOMD TFRecord CRC32C/protobuf parsing and binary scenario reading ([8a4d4f7](https://github.com/OpenDriveX/behavior-benchX/commit/8a4d4f77a5b76ba3db64a3d6ade894692ce7ca0b))
* **r12:** accelerate Drive WOSAC init/rollout, pure-C Evaluator batch, SMART CPU dataset prep, WOSAC metrics, and SMART CUDA kernels ([2d5313d](https://github.com/OpenDriveX/behavior-benchX/commit/2d5313db048ac535325a8558c705dde65bba8a66))
* **smart:** accelerate CPU motion tokenization, Fourier embedding, radius graph, and edge attention ([d702cf8](https://github.com/OpenDriveX/behavior-benchX/commit/d702cf890a1eca9f0d2aef11eb791fc6b639de13))
* **womd:** accelerate TFRecord CRC32C and protobuf connectivity parsing ([d33de6d](https://github.com/OpenDriveX/behavior-benchX/commit/d33de6de3b1bab579cac74c9b80819dadbfcdd5a))
* **wosac:** add C++20 CPU interaction, TTC, and cached-BVH road-edge kernels ([f83bcdd](https://github.com/OpenDriveX/behavior-benchX/commit/f83bcdd0d56a96bd2bf6d626f495a3e2b9dcfa4c))
* **wosac:** enable OpenMP for _C and accelerate WOSAC CPU metric kernels ([9f0b0b6](https://github.com/OpenDriveX/behavior-benchX/commit/9f0b0b6b87541924185edf8fe4982e4fcf086018))


### Documentation

* update README, benchmarks, and speed comparison chart ([d6d2957](https://github.com/OpenDriveX/behavior-benchX/commit/d6d2957e2103b8fdd3fc1402a871f582f4f39273))
