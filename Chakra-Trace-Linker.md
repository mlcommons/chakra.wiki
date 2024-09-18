## Introduction

This document provides an overview of the Chakra Trace Linking Tool, which is responsible for linking Chakra host execution traces with Chakra device traces to produce a unified trace that includes both CPU and GPU operations. Understanding these components is essential for analyzing the complete execution flow of PyTorch applications using the Chakra framework, particularly for performance optimization and simulation.

## TraceLinker Class Overview

The `TraceLinker` class is responsible for merging Chakra host and device execution traces into a comprehensive trace that includes both CPU and GPU operations, along with their dependencies and timing information.

### Key Responsibilities

- **Loading Traces**: Utilizes `ChakraHostTraceLoader` and `ChakraDeviceTraceLoader` to load host and device traces, respectively.
- **Enforcing Inter-Thread Order**: Identifies and enforces execution order between groups of operations across different threads to maintain realistic inter-thread dependencies.
- **Linking Traces**: Maps host operations to corresponding device operations, aligning CPU and GPU activities.
- **Constructing Enhanced Trace Data**: Combines the enriched information into a single data structure representing the enhanced Chakra execution trace (ET+).
- **Dumping Output**: Writes the enhanced trace data to the specified output file in JSON format.

### Key Components and Methods

- **Attributes**:
  - `chakra_host_trace_loader`: Instance of `ChakraHostTraceLoader` to load host traces.
  - `chakra_device_trace_loader`: Instance of `ChakraDeviceTraceLoader` to load device traces.
  - `id_assigner`: Instance of `UniqueIdAssigner` to maintain unique IDs across operations.

- **Methods**:
  - `link(chakra_host_trace, chakra_device_trace, output_file)`: Main method to perform the linking process.
  - `enforce_inter_thread_order(kineto_tid_cpu_ops_map, threshold)`: Ensures correct execution order across threads.
  - `link_traces(...)`: Coordinates the mapping and merging of host and device operations.
  - `map_host_to_device_ops(...)`: Maps host operations to their corresponding device operations.
  - `group_gpu_ops_by_cpu_launchers(...)`: Groups GPU operations based on their CPU launch events.
  - `construct_et_plus_data(...)`: Constructs the enhanced trace data structure.
  - `dump_chakra_execution_trace_plus(...)`: Writes the enhanced trace data to the output file.

### Important Considerations

- **Inter-Thread Dependencies**: The class identifies significant gaps in execution within threads to establish dependencies between operation groups across different threads.
- **Operator Mapping**: Host operators are linked to device operators based on unique identifiers and timestamps, ensuring accurate alignment.
- **Data Structures**: Utilizes dictionaries and lists to efficiently map and store relationships between operations.

---

### Usage Example

```bash
$ chakra_trace_link \
    --chakra-host-trace /path/to/chakra_host_trace \
    --chakra-device-trace /path/to/chakra_device_trace \
    --output-file /path/to/chakra_host_device_trace.json
```
