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

const ORGAN_TYPE_COUNT : u32 = 24u;
const ORGAN_TYPE_PROPELLER : u32 = 1u;

// Channel indices for the per-slot dot masks.
const OM_ACTIVE : u32 = 0u;
const OM_TYPE_X : u32 = 1u;
const OM_TYPE_Y : u32 = 2u;
const OM_THETA  : u32 = 3u;
const OM_LENGTH : u32 = 4u;
const OM_STATE0 : u32 = 5u;
const OM_POWER  : u32 = 6u;

const ORGAN_MASK_SEED : u32 = 0x6a09e667u;

fn sigmoid(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-x));
}

fn organ_mask_weight(slot: u32, channel: u32, gene_index: u32) -> f32 {
  // Deterministic pseudo-random weight in [-1, 1).
  // This behaves like a fixed mask array per (slot,channel).
  let n = slot * 997u + channel * 101u + gene_index * 37u;
  return rand01(ORGAN_MASK_SEED, n) * 2.0 - 1.0;
}

fn organ_dot(agent: ptr<function, Agent>, slot: u32, channel: u32) -> f32 {
  var acc = 0.0;
  for (var j: u32 = 0u; j < 10u; j = j + 1u) {
    acc += (*agent).gene[j] * organ_mask_weight(slot, channel, j);
  }
  return acc;
}

fn organ_dot_centered(agent: ptr<function, Agent>, slot: u32, channel: u32) -> f32 {
  // Same as organ_dot, but centers genes to roughly [-0.5, +0.5]
  // to avoid a positive bias when genes are stored in [0,1).
  var acc = 0.0;
  for (var j: u32 = 0u; j < 10u; j = j + 1u) {
    acc += ((*agent).gene[j] - 0.5) * organ_mask_weight(slot, channel, j);
  }
  return acc;
}

fn organs_build_for_agent(agent: ptr<function, Agent>) {
  // Clear organ array first (we compact active organs at the front)
  for (var k: u32 = 0u; k < ORGANS_PER_AGENT * ORGAN_STRIDE_FLOATS; k = k + 1u) {
    (*agent).organs[k] = 0.0;
  }

  let radius = (*agent).body[BODY_RADIUS];
  let max_len = ORGAN_MAX_LEN_WORLD;

  var out_count: u32 = 0u;

  for (var slot: u32 = 0u; slot < ORGANS_PER_AGENT; slot = slot + 1u) {
    // TEMP DEBUG: keep all organs active so we can see the variety.
    let a = 1.0;

    // --- Type selection ---
    // Use a continuous 2D selector so small mutations can flip to nearby types
    // without a one-hot / per-type encoding.
    let tx = organ_dot(agent, slot, OM_TYPE_X);
    let ty = organ_dot(agent, slot, OM_TYPE_Y);
    var ang = atan2(ty, tx); // [-PI, PI]
    if (ang < 0.0) {
      ang = ang + TAU;
    }
    let phase = ang / TAU; // [0,1)
    var type_idx = u32(floor(phase * f32(ORGAN_TYPE_COUNT)));
    if (type_idx >= ORGAN_TYPE_COUNT) {
      type_idx = ORGAN_TYPE_COUNT - 1u;
    }

    // --- Generic internal state + stable sign bit (centered so it balances) ---
    let flip_raw = organ_dot_centered(agent, slot, OM_STATE0);
    let state0 = tanh(flip_raw);

    // --- Polar placement ---
    let theta = sigmoid(organ_dot(agent, slot, OM_THETA)) * TAU;
    var length = sigmoid(organ_dot(agent, slot, OM_LENGTH)) * max_len;

    // Power factor in [0,1]
    let power = sigmoid(organ_dot_centered(agent, slot, OM_POWER));

    // For propellers, use signed length to flip direction.
    if (type_idx == ORGAN_TYPE_PROPELLER) {
      if (flip_raw < 0.0) {
        length = -length;
      }
      // Ensure a visible tail magnitude while preserving sign.
      let min_mag = ORGAN_PROPELLER_MIN_LEN_WORLD;
      length = sign(length) * max(abs(length), min_mag);
    } else {
      // Other types keep length positive.
      length = abs(length);
    }

    if (out_count < ORGANS_PER_AGENT) {
      let o = out_count * ORGAN_STRIDE_FLOATS;
      (*agent).organs[o + 0u] = f32(type_idx);
      (*agent).organs[o + 1u] = theta;
      (*agent).organs[o + 2u] = length;
      (*agent).organs[o + 3u] = f32(slot);    // debug: source slot
      (*agent).organs[o + 4u] = state0;
      (*agent).organs[o + 5u] = a;            // debug: activation score
      (*agent).organs[o + 6u] = power;
      (*agent).organs[o + 7u] = 0.0;
      out_count = out_count + 1u;
    }
  }

  (*agent).body[BODY_ORGAN_COUNT] = f32(out_count);
}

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

  // Build organs once from genes via slot masks (dot products)
  organs_build_for_agent(&temp_agent);
  agents_dst[i] = temp_agent;
}
