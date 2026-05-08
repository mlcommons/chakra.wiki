## 1. Introduction

This document describes how to generate Chakra execution traces synthetically, without collecting them from a real system.

Unlike the real-system trace collection flow described on the corresponding wiki page, synthetic trace generation does not require access to physical hardware or a deployed software stack. This makes it useful for early-stage research, rapid prototyping, and large-scale design-space exploration.

The tradeoff is that synthetic traces do not contain directly measured hardware-dependent performance results. Instead, they capture the structure of the workload before execution and rely on downstream simulators or performance models to estimate detailed runtime behavior. By contrast, traces collected from real systems may include measured execution information observed during an actual run.

Synthetic Chakra trace generation is especially useful in the following cases:

- You do not have access to the hardware platform of interest.
- You want to study future systems that do not yet exist.
- Real-system trace collection is too slow or cumbersome for large-scale design-space exploration.

## 2. Approaches for Synthetic Chakra Trace Generation

We have developed several tools for generating synthetic Chakra execution traces. This section provides a brief overview of the currently supported approaches.

### 2.1 STAGE

STAGE generates Chakra traces from high-level workload and system descriptions. It is particularly useful for studying distributed AI workloads, exploring parallelization strategies, and evaluating hypothetical hardware or interconnect configurations.

### 2.2 Flint

Flint provides another approach for synthetic Chakra trace generation. It can be used to construct Chakra traces without requiring execution on a real platform, enabling flexible workload generation for simulation and analysis.

## 3. Contributing Additional Generators

If you have developed another tool for synthetically generating Chakra traces and would like it to be listed here, please reach out to the Chakra community or open a contribution through the project repository.