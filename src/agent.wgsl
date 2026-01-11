// agent.wgsl
//
// Agent structure stored directly in GPU buffers as array<Agent>.
// Access: agents[id.x].gene[3] or agents[id.x].body[0]

// Organ layout (flat; no nested structs):
// Each agent has up to 12 organs, compacted at the front.
// Each organ record is ORGAN_STRIDE_FLOATS floats.
const ORGANS_PER_AGENT : u32 = 12u;
const ORGAN_STRIDE_FLOATS : u32 = 8u;

// Body semantic offsets for body array
const BODY_X  : u32 = 0u;
const BODY_Y  : u32 = 1u;
const BODY_VX : u32 = 2u;
const BODY_VY : u32 = 3u;
const BODY_R  : u32 = 4u;  // Red color channel
const BODY_G  : u32 = 5u;  // Green color channel
const BODY_B  : u32 = 6u;  // Blue color channel
const BODY_RADIUS : u32 = 7u;  // Agent collision radius
const BODY_COLLISION_COUNT : u32 = 8u;  // Number of collisions this frame (debug)
const BODY_ORGAN_COUNT : u32 = 9u;  // Active organs count (built once during cs_init)
const BODY_ANG : u32 = 10u;  // Orientation angle (radians)
const BODY_OMEGA : u32 = 11u;  // Angular velocity (radians/s)

struct Agent {
  gene: array<f32, 10>,
  body: array<f32, 12>,
  organs: array<f32, ORGANS_PER_AGENT * ORGAN_STRIDE_FLOATS>,
};

// === Helper functions ===

fn agent_get_pos(agent: ptr<function, Agent>) -> vec2<f32> {
  return vec2<f32>((*agent).body[BODY_X], (*agent).body[BODY_Y]);
}

fn agent_get_vel(agent: ptr<function, Agent>) -> vec2<f32> {
  return vec2<f32>((*agent).body[BODY_VX], (*agent).body[BODY_VY]);
}

fn agent_set_pos(agent: ptr<function, Agent>, p: vec2<f32>) {
  (*agent).body[BODY_X] = p.x;
  (*agent).body[BODY_Y] = p.y;
}

fn agent_set_vel(agent: ptr<function, Agent>, v: vec2<f32>) {
  (*agent).body[BODY_VX] = v.x;
  (*agent).body[BODY_VY] = v.y;
}

// === Gene->Color extraction ===
// RGB Color Masks for deterministic gene->color mapping via dot product
// Values range from -1 to 1 for maximum color diversity
const COLOR_MASK_R = array<f32, 10>(
  0.6694, -0.5318, 0.1784, 0.8246, -0.7088,
  0.3578, -0.4158, 0.5308, -0.0036, 0.7526
);
const COLOR_MASK_G = array<f32, 10>(
  -0.0958, 0.7868, -0.5626, 0.3086, 0.5642,
  -0.3404, 0.0934, -0.6154, 0.7424, -0.1688
);
const COLOR_MASK_B = array<f32, 10>(
  0.2364, -0.2302, 0.4468, -0.6804, 0.8694,
  -0.0542, 0.6312, -0.4214, 0.1242, 0.3868
);

// Extract RGB color from agent genes using dot product with masks
// Returns vec3<f32> with RGB values in [0, 1] range
fn agent_get_color(agent: ptr<function, Agent>) -> vec3<f32> {
  var r = 0.0;
  var g = 0.0;
  var b = 0.0;
  
  for (var j: u32 = 0u; j < 10u; j = j + 1u) {
    r += (*agent).gene[j] * COLOR_MASK_R[j];
    g += (*agent).gene[j] * COLOR_MASK_G[j];
    b += (*agent).gene[j] * COLOR_MASK_B[j];
  }
  
  // Normalize from [-5,5] to [0,1] range
  return vec3<f32>(
    clamp((r *0.5) +0.5, 0.0, 1.0),
    clamp((g  *0.5) +0.5, 0.0, 1.0),
    clamp((b  *0.5) +0.5, 0.0, 1.0)
  );
}

// Calculate radius from gene
fn agent_get_radius(agent: ptr<function, Agent>) -> f32 {
  return (2.0 + (*agent).gene[3] * 4.0) * AGENT_SCALE_WORLD;  // scaled world units
}

// === Agent Initialization ===
// Initialize all agent genes and body properties
fn agent_initialize(agent: ptr<function, Agent>, rng: ptr<function, PCGState>) {
  // Initialize genes: 10 floats in [0,1)
  for (var g: u32 = 0u; g < 10u; g = g + 1u) {
    (*agent).gene[g] = pcg_f32(rng);
  }

  // Initialize position and velocity
  let x = pcg_range(rng, 0.0, WORLD_SIZE);
  let y = pcg_range(rng, 0.0, WORLD_SIZE);

  (*agent).body[BODY_X] = x;
  (*agent).body[BODY_Y] = y;
  (*agent).body[BODY_VX] = 0.0;
  (*agent).body[BODY_VY] = 0.0;

  // Extract RGB color from genes
  let color = agent_get_color(agent);
  (*agent).body[BODY_R] = color.r;
  (*agent).body[BODY_G] = color.g;
  (*agent).body[BODY_B] = color.b;

  // Calculate and set radius
  (*agent).body[BODY_RADIUS] = agent_get_radius(agent);

  // Initialize collision counter
  (*agent).body[BODY_COLLISION_COUNT] = 0.0;

  // Organs count (filled during cs_init)
  (*agent).body[BODY_ORGAN_COUNT] = 0.0;

  // Orientation state
  (*agent).body[BODY_ANG] = pcg_range(rng, 0.0, TAU);
  (*agent).body[BODY_OMEGA] = 0.0;

  // Zero remaining body slots
  for (var k: u32 = 12u; k < 12u; k = k + 1u) {
    (*agent).body[k] = 0.0;
  }
}
