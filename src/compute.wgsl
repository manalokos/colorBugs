// compute.wgsl - Agent initialization
// NOTE: shared.wgsl + agent.wgsl are concatenated above this file at runtime.

@group(0) @binding(0)
var<storage, read> agents_src : array<Agent>;

@group(0) @binding(1)
var<storage, read_write> agents_dst : array<Agent>;

// params[0] = seed (f32 -> u32)
// params[1] = frame counter (optional)
// params[2..N] = additional random values injected from JS
@group(0) @binding(2)
var<storage, read> params : array<f32>;

@compute @workgroup_size(256)
fn cs_init(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&agents_dst)) {
    return;
  }

  let seed = u32(params[0]);
  
  // Initialize PCG RNG with unique state per agent
  var rng = pcg_init(seed, i);

  // Initialize agent using helper function from agent.wgsl
  var temp_agent = agents_dst[i];
  agent_initialize(&temp_agent, &rng);
  agents_dst[i] = temp_agent;
}
