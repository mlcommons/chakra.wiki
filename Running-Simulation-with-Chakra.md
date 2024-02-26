Chakra is a framework created to support multiple simulators with the aim of advancing performance benchmarking and co-design through standardized execution traces. It facilitates compatibility and performance evaluation across various machine learning models, software, and hardware, enhancing the co-design ecosystem for AI systems.

Currently, ASTRA-Sim supports Chakra trace as its input.

### Running ASTRA-Sim

You should provide the path prefix to the execution trace in --workload-configuration. Please note that ASTRA-sim's naming rule for execution traces follows the format {path prefix}.{npu_id}.et.

Please visit [link](https://astra-sim.github.io/astra-sim-docs/getting-started/argument-workload-config.html#using-chakra-execution-trace-and-kineto-traces-generated-by-pytorch) to see the instructions in detail with example.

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