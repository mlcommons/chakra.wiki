**Authors**: Saeed Rashidi, Joongun Park, and Taekyung Heo

## Introduction
This document outlines the process of collecting and simulating traces for performance projection and design space exploration using a simulator. This document covers the collection of PyTorch execution traces (ET) and Kineto traces, their linker, and the subsequent conversion into Chakra execution traces, a standardized format that encapsulates both CPU and GPU operation information.

## Overview of Trace Collection and Simulation Methodology
Chakra execution traces and the related toolchains enable the simulation of execution traces on a simulator. The figure below illustrates how the end-to-end flow works. The process begins by collecting traces from a PyTorch model. There are two types of traces collected from PyTorch: PyTorch ET and Kineto trace. We need to collect two different types of traces because each trace type covers aspects that the other cannot. While PyTorch ETs focus on CPU operators with explicit dependencies between them, Kineto traces encode GPU operators with their start and end times. To understand the differences between further, please refer to the table below, which highlights their differences and roles. After collecting these traces, we use a merger tool ([`trace_link.py`](https://github.com/facebookresearch/param/blob/main/train/compute/python/tools/trace_link.py)) to merge them into a single execution trace, known as PyTorch ET+. This format essentially follows the PyTorch ET schema but also encodes GPU operators and their dependencies. Subsequently, these traces are converted into the Chakra schema using the converter ([`et_converter.py`](https://github.com/mlcommons/chakra/blob/main/et_converter/et_converter.py)). Finally, you can use any Chakra-compatible simulator, with ASTRA-sim currently serving as a reference implementation.

<p align="center">
  <img width="505" a lt="Screenshot 2024-01-03 at 4 10 32 PM" src="https://github.com/mlcommons/chakra/assets/7621438/67228699-cec5-4a4d-b03e-e76647a80ce8">
</p>

<div align="center">
| Trace Data Category | PyTorch ET | Kineto Trace |
|---------------------|------------|--------------|
| **Event Timestamps** | No | Yes |
| **Host Events** | Yes | Yes |
| **Device (GPU) Events** | No | Yes |
| **Operator Inputs** | Yes | Partial |
| **Operator Outputs** | Yes | No |
| **Events Hierarchy** | Explicit (call stack) | Implicit (time-based) |
| **Operator Schema** | Yes | No |
| **Data Dependencies** | Yes | No |
| **Comms Data** | Yes | No |
</div>

## From Raw Traces to Chakra: A Step-by-Step Conversion Guide
This section provides a step-by-step guide on collecting traces and converting them into Chakra traces.

### Collecting PyTorch Execution Traces
This section provides guidance on collecting PyTorch execution traces, vital for understanding CPU operations during model execution. PyTorch execution traces can be collected using the ExecutionTraceObserver in PyTorch, implemented [here](https://github.com/pytorch/pytorch/blob/main/torch/csrc/profiler/standalone/execution_trace_observer.cpp). To collect execution traces, instantiate the observer and manage the profiling start and stop. Below is an example of execution trace profiling:
```
def test_execution_trace_start_stop(self):
    et = ExecutionTraceObserver()
    et.register_callback("trace_result.et.json")
    for idx in range(10):
        if idx == 3:
            et.start()
        elif idx == 5:
            et.stop()
            et.unregister_callback()
        with record_function(f"## LOOP {idx} ##"):
            self.payload(use_cuda=use_cuda)
```
Alternatively, [the param benchmark code](https://github.com/facebookresearch/param/blob/main/train/compute/python/pytorch/run_benchmark.py) demonstrates how the benchmark code collects execution traces from PyTorch.

### Collecting Kineto Traces
Following the PyTorch ET collection, the next step is to gather Kineto traces, which provide insights into GPU operators of the model. You can collect Kineto traces by using `torch.profiler.profile` Please make sure to call `prof.step()` at the end of each iteration.
```
import torch

def trace_handler(prof):
    prof.export_chrome_trace("./kineto_trace.json")

def main():
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=torch.profiler.schedule(wait=0, warmup=2, active=1),
        record_shapes=True,
        on_trace_ready=trace_handler,
    ) as prof:
...
            prof.step()
```

### Merging Traces
After collecting both trace types, we describe how to merge them into a unified file for conversion into a Chakra execution trace.  Use `trace_link.py` to merge a PyTorch ET with a Kineto trace into PyTorch ET+. This process should be repeated for all ranks.
```
$ git clone --recurse-submodules git@github.com:facebookresearch/param.git
$ cd param
$ pip3 install -r requirements.txt
$ pip3 install .
$ python3 ./tools/trace_link.py --et-file <PyTorch ET Path> --kineto-file <Kineto Trace Path> --exact-match --annotation 'enumerate(DataLoader)#_MultiProcessingDataLoaderIter.__next__'
```

### Converting to Chakra Execution Trace
Next, the merged trace is converted into the Chakra execution trace format, making it suitable for simulation and analysis.
```
$ git clone --recurse-submodules git@github.com:mlcommons/chakra.git
$ cd chakra
$ pip3 install .
$ python3 -m chakra.et_converter.et_converter --input_type PyTorch --input_filename <PyTorch ET+ Path> --output_filename <Chakra ET Path> --num_dims 1
```

### Running Simulation
Finally, this section covers running the traces on a simulator for performance estimation and design space exploration. You should provide the path prefix to the execution trace in `--workload-configuration`. The naming rule for execution traces follows the format {path prefix}.{npu_id}.et.
```
$ git clone --recurse-submodules git@github.com:astra-sim/astra-sim.git
$ cd ./astra-sim/
$ ./build/astra_analytical/build.sh
$ ./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
  --workload-configuration=<Chakra ET Path Prefix> \
  --system-configuration=./inputs/system/FullyConnected.json \
  --network-configuration=./inputs/network/analytical/FullyConnected.yml \
  --remote-memory-configuration=./inputs/remote_memory/analytical/no_memory_expansion.json
```

## Closing Remarks
ASTRA-sim and PARAM provide example commands and traces for simulating pre-collected PyTorch execution traces on ASTRA-sim. For more information, refer to the README file: [ASTRA-sim README](https://github.com/astra-sim/astra-sim/#using-chakra-execution-trace-and-kineto-traces-generated-by-pytorch). Additionally, check out the code example at [here](https://github.com/mlcommons/chakra/files/13070754/examples.tgz) for a practical demonstration of collecting PyTorch execution traces and Kineto traces, as illustrated by comparing two files (`vimdiff dlrm_main_vanilla.py dlrm_main_saeed.py`).