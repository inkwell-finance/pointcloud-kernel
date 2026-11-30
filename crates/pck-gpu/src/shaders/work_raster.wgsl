//#include "abi"

// Group 1 as seen by the raster passes.
@group(1) @binding(0) var<storage, read> work_items: array<WorkItem>;
@group(1) @binding(1) var<storage, read_write> counters: array<atomic<u32>>;
