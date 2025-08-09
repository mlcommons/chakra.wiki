# Overview
This page explains how [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) integrates Chakra profiling into its base model class, `ModelPT`.
NeMo (Neural Modules) is a PyTorch-native toolkit for building, training, and deploying state-of-the-art AI models in ASR, NLP, and TTS.
`ModelPT` serves as the base PyTorch Lightning module for all NeMo models, providing standardized training, checkpointing, and profiling capabilities.

Chakra profiling is available as an optional feature in ModelPT and enables aligned host-side and device-side execution traces that can be merged for deeper performance analysis.

## What is NVIDIA NeMo
NVIDIA NeMo is a PyTorch-native toolkit for building, training, and deploying state-of-the-art AI models across domains such as speech (ASR/TTS), language (NLP/LLM), and multimodal tasks. It provides modular configurations via Hydra/OmegaConf, and training orchestration on single- and multi-GPU systems through Lightning (PyTorch Lightning). NeMo’s collections include ready-to-use models and recipes, while the core layers implement shared infrastructure such as configuration handling, saving/restoring, and distributed training utilities.

## What ModelPT is in NeMo
`ModelPT` (defined in `nemo/core/classes/modelPT.py`) is the base class that NeMo models inherit to gain standardized behavior around configuration, data setup, optimization, saving/restoring, and trainer integration. It subclasses Lightning’s LightningModule and NeMo’s Model, and centralizes lifecycle hooks and utilities that every NeMo model relies on. In short, ModelPT is the canonical “model recipe” layer in NeMo that ties together configuration, data, training, profiling, and persistence in a consistent way across tasks.

## Enabling Chakra Profiling in `ModelPT`

[_setup_chakra_profiling in ModelPT](https://github.com/NVIDIA/NeMo/blob/6251117f4c12288bd9e12bbbf43b0720153d542f/nemo/core/classes/modelPT.py#L1808)
```
 def _setup_chakra_profiling(self):
        """Enables chakra profiling
        To use, add the following options to the model config:
        ## Chakra profiling options
        chakra_profile:
            enabled: False
            start_step: 2  # Global batch to start profiling
            end_step: 2 # Global batch to end profiling
            warmup_steps: 0  # Global batch to start profiling
            active_steps: 1  # Global batch to start profiling
            trace_dir: None # Path to store the profile output file
        """
        if self.cfg.get('chakra_profile', None) is not None:
            if self.cfg.chakra_profile.get('enabled', False):

                from torch.profiler import ExecutionTraceObserver

                from nemo.utils.env_var_parsing import get_envint

                self._chakra_profile_enabled = True
                self._chakra_profile_start_step = self.cfg.chakra_profile.get('start_step', 0)
                self._chakra_profile_end_step = self.cfg.chakra_profile.get('end_step', 0)
                trace_dir = self.cfg.chakra_profile.get('trace_dir', None)

...
                self._et = ExecutionTraceObserver()
                self._prof = torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    schedule=torch.profiler.schedule(wait=0, warmup=warmup_steps, active=active_steps),
                    execution_trace_observer=self._et,
                )
```

The `_setup_chakra_profiling()` method configures Chakra profiling inside NeMo’s `ModelPT` class. It reads the `chakra_profile` section from the model’s configuration and, if enabled, initializes both an `ExecutionTraceObserver` (for host-side traces) and the `Kineto` for device-side traces.


Chakra profiling is controlled via the chakra_profile section in the NeMo Hydra configuration.
Key parameters include:
enabled: Boolean flag to turn profiling on/off.
trace_dir: Output directory for profiling data.
start_step / end_step: Training step range to capture traces.
warmup_steps / active_steps: Control Kineto’s profiling schedule.

## How Chakra is integrated into ModelPT
Chakra profiling is integrated as a first-class, opt-in feature within ModelPT and is wired through three key areas: configuration, setup, and training-time hooks. The configuration lives under cfg.chakra_profile. When present and enabled, the model will initialize a coordinated ET (Execution Trace) and Kineto capture that runs for a precise global-step window and writes per-rank outputs to dedicated directories.

The integration is initialized in `_setup_chakra_profiling()`. This method checks self.cfg.chakra_profile.enabled, validates trace_dir, and prepares two subdirectories inside it: one for ET outputs (`_chakra_trace_dir`) and one for Kineto outputs (`_kineto_trace_dir`). _setup_chakra_profiling() constructs an `ExecutionTraceObserver` and a `torch.profiler.profile` instance with CPU and CUDA activities and a schedule defined by the specified warmup and active step counts. The ET observer is passed to the profiler through the execution_trace_observer parameter so both traces are driven in sync.