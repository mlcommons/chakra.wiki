### Running ASTRA-Sim

`$ git clone --recurse-submodules git@github.com:astra-sim/astra-sim.git`
`$ cd ./astra-sim/`
`$ ./build/astra_analytical/build.sh`
`$ ./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \`
  `--workload-configuration=<Chakra ET Path Prefix> \`
  `--system-configuration=./inputs/system/FullyConnected.json \`
  `--network-configuration=./inputs/network/analytical/FullyConnected.yml \`
  `--remote-memory-configuration=./inputs/remote_memory/analytical/no_memory_expansion.json`