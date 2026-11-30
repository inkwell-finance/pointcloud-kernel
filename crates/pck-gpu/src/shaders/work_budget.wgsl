//#include "abi"

// Group 1 as seen by the budget passes.
@group(1) @binding(0) var<storage, read_write> work_items: array<WorkItem>;
@group(1) @binding(1) var<storage, read_write> counters: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> budget: array<u32>;
@group(1) @binding(3) var<storage, read_write> indirect: array<u32>;
