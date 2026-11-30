//#include "abi"

// Group 3: the per-group pass parameters, bound with a dynamic offset of group * 256 bytes.
@group(3) @binding(0) var<uniform> group_params: GroupParams;
