// Render-only WGSL
// NOTE: shared.wgsl + agent.wgsl are concatenated above this file at runtime.

@group(0) @binding(0)
var<storage, read> agents : array<Agent>;

// Flat render params (read-only storage):
// renderParams[0] = zoom
// renderParams[1] = centerX
// renderParams[2] = centerY
// renderParams[3] = timeSeconds
@group(0) @binding(1)
var<storage, read> renderParams : array<f32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) local: vec2<f32>,
  @location(1) color: vec3<f32>,
  @location(2) @interpolate(flat) iid: u32,
};

const ORGAN_TYPE_PROPELLER : u32 = 1u;

fn is_interior_type(t: u32) -> bool {
  // Basic starter set: 2=vesicle, 3=neuron (interior)
  return (t == 2u) || (t == 3u);
}

fn type_color(t: u32) -> vec3<f32> {
  let h = hash_u32(t * 1664525u + 1013904223u);
  let r = f32(h & 255u) * (1.0 / 255.0);
  let g = f32((h >> 8u) & 255u) * (1.0 / 255.0);
  let b = f32((h >> 16u) & 255u) * (1.0 / 255.0);
  // Lift away from black so types are visible.
  return vec3<f32>(r, g, b) * 0.8 + vec3<f32>(0.2);
}

fn dist_to_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
  let ab = b - a;
  let ap = p - a;
  let denom = dot(ab, ab);
  if (denom < 1e-6) {
    return length(ap);
  }
  let t = clamp(dot(ap, ab) / denom, 0.0, 1.0);
  let q = a + ab * t;
  return length(p - q);
}

@vertex
fn vs_render(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) iid: u32
) -> VSOut {
  // Two triangles (6 verts) forming a quad around the agent.
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0)
  );
  let local = corners[vid];

  if (iid >= arrayLength(&agents)) {
    var out_bad: VSOut;
    out_bad.pos = vec4<f32>(-2.0, -2.0, 0.0, 1.0);
    out_bad.local = vec2<f32>(0.0, 0.0);
    return out_bad;
  }

  let x = agents[iid].body[BODY_X];
  let y = agents[iid].body[BODY_Y];
  let radius = agents[iid].body[BODY_RADIUS];
  let color = vec3<f32>(
    agents[iid].body[BODY_R],
    agents[iid].body[BODY_G],
    agents[iid].body[BODY_B]
  );

  let zoom = renderParams[0];
  let cx = renderParams[1];
  let cy = renderParams[2];

  // Expand quad to include external organs with a fixed world extension
  let r_world = radius + ORGAN_RENDER_MAX_EXT_WORLD;
  let world_px = vec2<f32>(x, y) + local * r_world;

  // Camera transform: screen_px = (world - center) * zoom + half
  let half = vec2<f32>(WORLD_SIZE * 0.5, WORLD_SIZE * 0.5);
  let screen_px = (world_px - vec2<f32>(cx, cy)) * zoom + half;

  // Convert pixel coords [0..1024) to clip space [-1..1]
  // Note: y is flipped so +y goes up.
  let ndc_x = (screen_px.x / (WORLD_SIZE - 1.0)) * 2.0 - 1.0;
  let ndc_y = 1.0 - (screen_px.y / (WORLD_SIZE - 1.0)) * 2.0;

  var out: VSOut;
  out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
  out.local = local;
  out.color = color;
  out.iid = iid;
  return out;
}

@fragment
fn fs_render(
  @location(0) local: vec2<f32>,
  @location(1) color: vec3<f32>,
  @location(2) @interpolate(flat) iid: u32
) -> @location(0) vec4<f32> {
  let r = length(local);
  if (r > 1.0) {
    discard;
  }

  // Body occupies a smaller disc inside the expanded quad.
  // body_r is radius expressed in this quad's normalized local space.
  var radius_world = 1.0;
  var r_world = 1.0;
  var body_r = 0.2;
  if (iid < arrayLength(&agents)) {
    radius_world = agents[iid].body[BODY_RADIUS];
    r_world = radius_world + ORGAN_RENDER_MAX_EXT_WORLD;
    body_r = radius_world / r_world;
  }
  let in_body = r <= body_r;

  // Default: body fill is 90% transparent; outside is transparent.
  var out_rgb = select(vec3<f32>(0.0), color, in_body);
  var out_alpha = select(0.0, 0.1, in_body);

  // Draw organ lines (radial, from body surface outward) colored by type.
  if (iid < arrayLength(&agents)) {
    let tsec = renderParams[3];
    let max_len = ORGAN_MAX_LEN_WORLD;
    let organ_count = u32(agents[iid].body[BODY_ORGAN_COUNT]);
    let body_ang = agents[iid].body[BODY_ANG];

    // Interior organs (circles): diameter = organ length; circle is tangent to body at theta.
    if (in_body) {
      var best_inner_a = 0.0;
      var best_inner_rgb = vec3<f32>(0.0);

      for (var k: u32 = 0u; k < ORGANS_PER_AGENT; k = k + 1u) {
        if (k >= organ_count) { break; }
        let o = k * ORGAN_STRIDE_FLOATS;
        let type_idx = u32(agents[iid].organs[o + 0u]);
        if (!is_interior_type(type_idx)) { continue; }

        let theta = agents[iid].organs[o + 1u] + body_ang;
        let len_world = abs(agents[iid].organs[o + 2u]);

        // Convert world length to local normalized coords in the expanded quad.
        let d_world = min(len_world, max_len);
        let len_norm = d_world / r_world;
        let org_r = clamp(0.5 * len_norm, 0.0, body_r);
        if (org_r <= 1e-6) { continue; }

        var dir = vec2<f32>(cos(theta), sin(theta));
        // If the diameter (len_world) exceeds the agent radius, anchor the circle
        // on the opposite side so it "starts" past the center toward -dir.
        if (len_world > radius_world) {
          dir = -dir;
        }
        // Point on the body surface at this direction.
        let p_edge = dir * body_r;
        // Center moved inward so circle edge touches p_edge.
        let c = p_edge - dir * org_r;

        let d = length(local - c) - org_r;
        let aa = 1.0 - smoothstep(0.002, 0.01, abs(d));
        if (aa > best_inner_a) {
          best_inner_a = aa;
          best_inner_rgb = type_color(type_idx);
        }
      }

      if (best_inner_a > 0.0) {
        out_rgb = mix(out_rgb, best_inner_rgb, best_inner_a);
        out_alpha = max(out_alpha, best_inner_a);
      }
    }

    var best_a = 0.0;
    var best_rgb = vec3<f32>(0.0);

    // Thickness in local coords (relative to expanded quad)
    let thickness = 0.02;

    for (var k: u32 = 0u; k < ORGANS_PER_AGENT; k = k + 1u) {
      if (k >= organ_count) { break; }
      let o = k * ORGAN_STRIDE_FLOATS;
      let type_idx = u32(agents[iid].organs[o + 0u]);
      let theta = agents[iid].organs[o + 1u] + body_ang;
      var len_world = agents[iid].organs[o + 2u];
      let state0 = agents[iid].organs[o + 4u];

      // Normalize length into local coord space.
      // Length sign reverses tail direction; magnitude uses abs(length).
      let dir = vec2<f32>(cos(theta), sin(theta));
      let sgn = select(-1.0, 1.0, len_world >= 0.0);
      len_world = min(abs(len_world), max_len);
      let len_norm = len_world / r_world;

      // Propeller: tangent tail with wiggle.
      if (type_idx == ORGAN_TYPE_PROPELLER) {
        let tan = vec2<f32>(-dir.y, dir.x) * sgn;
        // Anchor at the body surface; the wiggle grows toward the tip.
        let base = dir * body_r;
        let tail_len = (len_world * ORGAN_PROPELLER_TAIL_MULT) / r_world;
        let amp = 0.08 * clamp(tail_len / (body_r + 1e-5), 0.0, 1.0);
        let cycles_along_tail = 2.0; // lower spatial frequency -> smoother wave
        let speed = 8.0;
        let phase0 = -tsec * speed + state0 * 6.0;

        // Smooth polyline with many segments to avoid zig-zag artifacts.
        let SEGMENTS: u32 = 16u;

        // Taper thickness toward the tip (thinner tip).
        let thick_base = thickness * 1.0;
        let thick_tip = thickness * 0.14;

        var prev_s = 0.0;
        var prev = base;
        var aa = 0.0;

        for (var si: u32 = 1u; si <= SEGMENTS; si = si + 1u) {
          let s = f32(si) / f32(SEGMENTS);
          let wave = sin(phase0 + s * cycles_along_tail * TAU);
          let cur = base + tan * (tail_len * s) + dir * (wave * amp * s);

          let d = dist_to_segment(local, prev, cur);
          let s_mid = (prev_s + s) * 0.5;
          let th = mix(thick_base, thick_tip, s_mid);
          let a = 1.0 - smoothstep(th, th * 2.2, d);
          aa = max(aa, a);

          prev = cur;
          prev_s = s;
        }
        if (aa > best_a) {
          best_a = aa;
          // Propeller color: blue
          best_rgb = vec3<f32>(0.0, 0.25, 1.0);
        }
      } else {
        // Default exterior organ: radial line.
        let a = dir * body_r;
        let b = dir * (body_r + len_norm);
        let d = dist_to_segment(local, a, b);
        let aa = 1.0 - smoothstep(thickness, thickness * 2.0, d);
        if (aa > best_a) {
          best_a = aa;
          best_rgb = type_color(type_idx);
        }
      }
    }

    if (best_a > 0.0) {
      out_rgb = mix(out_rgb, best_rgb, best_a);
      out_alpha = max(out_alpha, best_a);
    }

    // Opaque cell wall (ring) drawn last so it stays crisp.
    // Ring thickness in local coords.
    let wall_thickness = 0.03;
    let wall_d = abs(r - body_r);
    let wall_a = 1.0 - smoothstep(wall_thickness, wall_thickness * 1.8, wall_d);
    if (wall_a > 0.0) {
      out_rgb = mix(out_rgb, color, wall_a);
      out_alpha = max(out_alpha, wall_a);
    }
  }

  if (out_alpha <= 0.0) {
    discard;
  }

  return vec4<f32>(out_rgb, out_alpha);
}
