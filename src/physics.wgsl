// physics.wgsl
// Physics simulation pass for agent movement and interactions.
// NOTE: shared.wgsl + agent.wgsl are concatenated above this file at runtime.

@group(0) @binding(0)
var<storage, read> agents_src : array<Agent>;

@group(0) @binding(1)
var<storage, read_write> agents_dst : array<Agent>;

// params[0] = seed (f32 -> u32)
// params[1] = frame counter
// params[2..N] = additional random values injected from JS
@group(0) @binding(2)
var<storage, read> params : array<f32>;

@compute @workgroup_size(256)
fn cs_physics(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&agents_src)) {
    return;
  }

  // Copy to function memory for easier access
  var agent = agents_src[i];

  // Orientation state
  var ang = agent.body[BODY_ANG];
  // Middle ground: keep a fraction of previous velocity/omega.
  // Set these to 0.0 for no inertia, or closer to 1.0 for strong inertia.
  let inertia_lin = 0.2;
  let inertia_ang = 0.2;
  var omega = agent.body[BODY_OMEGA] * inertia_ang;

  // Apply gravity
  let gravity = 0.0;  // pixels/s² (disabled)
  let p = agent_get_pos(&agent);
  var v = agent_get_vel(&agent) * inertia_lin;
  
  v.y = v.y + gravity * DT;

  // --- Propellers: thrust + torque ---
  let my_radius = agent.body[BODY_RADIUS];
  let organ_count = u32(agent.body[BODY_ORGAN_COUNT]);

  // Physical-ish scaling: treat agent as a 2D disc.
  // This makes translation vs rotation depend on radius and mass.
  let density = 0.08; // arbitrary; tune to taste
  let mass = max(0.001, density * PI * my_radius * my_radius);
  let inv_mass = 1.0 / mass;
  let inertia = max(0.001, 0.5 * mass * my_radius * my_radius);
  let inv_inertia = 1.0 / inertia;

  // Tunables (MVP)
  // Scale with size so shrinking agents doesn't make them accelerate wildly.
  // Since mass ~ r^2, scaling force by r^2 keeps linear acceleration roughly invariant.
  let prop_force = 26000.0 * (AGENT_SCALE_WORLD * AGENT_SCALE_WORLD);
  let torque_arm = 0.35;  // reduce effective lever arm so not all force becomes spin

  for (var k: u32 = 0u; k < ORGANS_PER_AGENT; k = k + 1u) {
    if (k >= organ_count) { break; }
    let o = k * ORGAN_STRIDE_FLOATS;
    let type_idx = u32(agent.organs[o + 0u]);
    if (type_idx != 1u) { // ORGAN_TYPE_PROPELLER
      continue;
    }

    let theta_local = agent.organs[o + 1u];
    let theta = ang + theta_local;
    var len_world = agent.organs[o + 2u];
    let power = clamp(agent.organs[o + 6u], 0.0, 1.0);

    // Length sign flips the tail direction; thrust follows tail direction (tangent), pushing opposite.
    let sgn = select(-1.0, 1.0, len_world >= 0.0);
    len_world = abs(len_world);

    let dir = vec2<f32>(cos(theta), sin(theta));
    let tan = vec2<f32>(-dir.y, dir.x) * sgn;

    // Apply force at the attachment point on the surface.
    let rvec = dir * my_radius;
    let force = (-tan) * (prop_force * power);

    // Linear acceleration
    v = v + force * inv_mass * DT;

    // Torque (2D cross product r x F)
    let r_eff = rvec * torque_arm;
    let torque = r_eff.x * force.y - r_eff.y * force.x;
    omega = omega + torque * inv_inertia * DT;
  }

  ang = ang + omega * DT;

  // Integrate position using velocity
  var nx = p.x + v.x * DT;
  var ny = p.y + v.y * DT;

  // Wall collisions with bounce (no wrapping)
  let restitution = 0.8;
  
  if (nx - my_radius < 0.0) {
    nx = my_radius;
    v.x = -v.x * restitution;
  }
  if (nx + my_radius > WORLD_SIZE) {
    nx = WORLD_SIZE - my_radius;
    v.x = -v.x * restitution;
  }
  if (ny - my_radius < 0.0) {
    ny = my_radius;
    v.y = -v.y * restitution;
  }
  if (ny + my_radius > WORLD_SIZE) {
    ny = WORLD_SIZE - my_radius;
    v.y = -v.y * restitution;
  }
  
  agent_set_vel(&agent, v);
  agent_set_pos(&agent, vec2<f32>(nx, ny));

  // Rigid body collisions (O(n²) - checking all agents)
  let my_pos = vec2<f32>(nx, ny);
  var collision_vel = vec2<f32>(0.0, 0.0);
  var collision_count = 0u;

  for (var j: u32 = 0u; j < arrayLength(&agents_src); j = j + 1u) {
    if (j == i) { continue; }

    let other_pos = vec2<f32>(agents_src[j].body[BODY_X], agents_src[j].body[BODY_Y]);
    let other_radius = agents_src[j].body[BODY_RADIUS];
    
    // Vector from other to me (no wrapping - bounded world)
    let delta = my_pos - other_pos;
    
    let dist = length(delta);
    let min_dist = my_radius + other_radius;
    
    // Collision detected
    if (dist < min_dist && dist > 0.001) {
      let overlap = min_dist - dist;
      let normal = normalize(delta);
      
      // Separate agents (push away from collision)
      let separation = normal * overlap * 0.5;
      nx = nx + separation.x;
      ny = ny + separation.y;
      
      // Bounce velocity (elastic collision approximation)
      let other_vel = vec2<f32>(agents_src[j].body[BODY_VX], agents_src[j].body[BODY_VY]);
      let relative_vel = v - other_vel;
      let vel_along_normal = dot(relative_vel, normal);
      
      if (vel_along_normal < 0.0) {
        let collision_restitution = 0.8;  // Bounciness (0=sticky, 1=perfectly elastic)
        collision_vel = collision_vel - normal * vel_along_normal * collision_restitution;
        collision_count = collision_count + 1u;
      }
    }
  }

  // Apply collision response
  if (collision_count > 0u) {
    let damping = 0.95;
    let new_vel = (v + collision_vel) * damping;
    agent_set_vel(&agent, new_vel);
    
    // Update position with collision separation
    agent_set_pos(&agent, vec2<f32>(nx, ny));
  }
  
  // Store collision count for debugging
  agent.body[BODY_COLLISION_COUNT] = f32(collision_count);

  // Store orientation + velocity
  agent.body[BODY_ANG] = ang;
  agent.body[BODY_OMEGA] = omega;
  agent_set_vel(&agent, v);

  // TODO: Add forces, interactions here

  // Write back to destination buffer
  agents_dst[i] = agent;
}
