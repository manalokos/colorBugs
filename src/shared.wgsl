// shared.wgsl
// Common constants and variables used across all shaders.
// This file is prepended to agent.wgsl, compute.wgsl, and render.wgsl.

const WORLD_SIZE : f32 = 1024.0;
const DT : f32 = 1.0 / 60.0;
const PI : f32 = 3.141592653589793;
const TAU : f32 = 6.283185307179586;

// Global scale factor for agent size vs world.
// Set to 0.1 to make agents 10× smaller in world units.
const AGENT_SCALE_WORLD : f32 = 0.1;

// === Organ sizing (world units; independent of agent radius) ===
// These are global knobs so organs don't shrink/grow with the agent.
const ORGAN_MAX_LEN_WORLD : f32 = 18.0 * AGENT_SCALE_WORLD;
const ORGAN_PROPELLER_MIN_LEN_WORLD : f32 = 10.0 * AGENT_SCALE_WORLD;
const ORGAN_PROPELLER_TAIL_MULT : f32 = 2.0;
// Extra padding so long tails are always inside the render quad.
const ORGAN_RENDER_MAX_EXT_WORLD : f32 = ORGAN_MAX_LEN_WORLD * ORGAN_PROPELLER_TAIL_MULT + 4.0 * AGENT_SCALE_WORLD;

// === RNG: PCG (Permuted Congruential Generator) ===
// Robust, high-quality pseudo-random number generator for GPU.
// Reference: https://www.pcg-random.org/
// 32-bit implementation (PCG-XSH-RR)

// PCG state for stateful RNG
struct PCGState {
  state: u32,
  inc: u32,
};

// PCG step: advance state and return random u32
fn pcg_step(rng: ptr<function, PCGState>) -> u32 {
  let oldstate = (*rng).state;
  (*rng).state = oldstate * 747796405u + (*rng).inc;
  let word = ((oldstate >> ((oldstate >> 28u) + 4u)) ^ oldstate) * 277803737u;
  return (word >> 22u) ^ word;
}

// Initialize PCG state from seed
fn pcg_init(seed: u32, seq: u32) -> PCGState {
  var rng: PCGState;
  rng.state = 0u;
  rng.inc = (seq << 1u) | 1u;
  let tmp1 = pcg_step(&rng);
  rng.state = rng.state + seed;
  let tmp2 = pcg_step(&rng);
  return rng;
}

// Generate random f32 in [0, 1)
fn pcg_f32(rng: ptr<function, PCGState>) -> f32 {
  let u = pcg_step(rng);
  return f32(u) * (1.0 / 4294967296.0);
}

// Generate random f32 in [min, max)
fn pcg_range(rng: ptr<function, PCGState>, min: f32, max: f32) -> f32 {
  return min + pcg_f32(rng) * (max - min);
}

// === Stateless RNG (hash-based, for one-off random values) ===
// Useful when you need deterministic random values without maintaining state.

// Hash u32 -> u32 (MurmurHash3-inspired finalizer)
fn hash_u32(x: u32) -> u32 {
  var v = x;
  v ^= v >> 16u;
  v *= 0x7feb352du;
  v ^= v >> 15u;
  v *= 0x846ca68bu;
  v ^= v >> 16u;
  return v;
}

// Hash vec2<u32> -> u32 (2D coordinate hashing)
fn hash_u32_2d(p: vec2<u32>) -> u32 {
  return hash_u32(p.x ^ (p.y * 0x9e3779b9u));
}

// Stateless random f32 in [0, 1) from seed and index
fn rand01(seed: u32, n: u32) -> f32 {
  let h = hash_u32(seed ^ (n * 747796405u + 2891336453u));
  return f32(h) * (1.0 / 4294967296.0);
}

// Stateless random f32 in [0, 1) from 2D coordinate
fn rand01_2d(seed: u32, p: vec2<u32>) -> f32 {
  let h = hash_u32_2d(p) ^ seed;
  return f32(hash_u32(h)) * (1.0 / 4294967296.0);
}
