// Render-only WGSL
// NOTE: shared.wgsl + agent.wgsl are concatenated above this file at runtime.

@group(0) @binding(0)
var<storage, read> agents : array<Agent>;

// Flat render params (read-only storage):
// renderParams[0] = zoom
// renderParams[1] = centerX
// renderParams[2] = centerY
@group(0) @binding(1)
var<storage, read> renderParams : array<f32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) local: vec2<f32>,
  @location(1) color: vec3<f32>,
};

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

  // Use agent's actual radius
  let r_world = radius;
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
  return out;
}

@fragment
fn fs_render(
  @location(0) local: vec2<f32>,
  @location(1) color: vec3<f32>
) -> @location(0) vec4<f32> {
  if (length(local) > 1.0) {
    discard;
  }
  return vec4<f32>(color, 1.0);
}
