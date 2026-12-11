// A (2, 3) torus knot with a second periodic sweep around its centerline.
// params0 = (phase in radians, mirror flag, number of strands, weave width).
fn curve(t: f32, strand: f32, phase: f32) -> vec3f {
  let longitude = 2.0 * t + 1.5707963 + 0.085 * sin(phase);
  let latitude = 3.0 * t + 0.08 * cos(phase);
  let radial = vec3f(cos(longitude), sin(longitude), 0.0);
  let radius = 1.85 + 0.84 * cos(latitude);
  let theta = (strand / u_material.params0.z) * 6.2831853;

  // Vary the braid pitch and thickness while keeping the seam closed.
  let turn = 4.0 * t + theta + phase + 0.31 * sin(6.0 * t - phase);
  let spread = u_material.params0.w;
  let width = (0.25 + 1.5 * spread)
    * (0.46 + 0.1 * cos(6.0 * t + 2.0 * phase) + 0.06 * cos(theta * 3.0));
  let raw = 0.85 * cos(turn) * radial + vec3f(0.0, 0.0, sin(turn));
  let tangent = normalize(
    radius * 2.0 * vec3f(-radial.y, radial.x, 0.0)
    - 2.52 * sin(latitude) * radial + vec3f(0.0, 0.0, 2.955 * cos(latitude))
  );
  let offset = width * (raw - 0.29 * dot(raw, tangent) * tangent);
  let spine = radius * radial + vec3f(0.0, 0.0, 0.985 * sin(latitude));
  return (spine + offset) * vec3f(1.27, 0.91, 1.0);
}

fn orbit_point(p: vec3f) -> vec3f {
  let a = u_material.orbit;
  let xz = vec2f(a.y * p.x - a.x * p.z, a.y * p.z + a.x * p.x);
  return vec3f(xz.x, a.w * p.y - a.z * xz.y, a.z * p.y + a.w * xz.y);
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
  var out: VertexOutput;
  let phase = u_material.params0.x;
  let t = in.uv.x;
  let strand = in.uv.y;
  let center = curve(t, strand, phase);
  let tangent = normalize(curve(t + 0.0007, strand, phase) - curve(t - 0.0007, strand, phase));
  let ax = normalize(cross(tangent, vec3f(0.0, 0.0, 1.0)));
  let ay = cross(tangent, ax);
  let frame = ax * in.normal.x + ay * in.normal.y;
  let normal = orbit_point(frame);
  let radius = 0.0115 * (0.93 + 0.35 * cos(1.5707963 * strand));
  var p = orbit_point(center) + radius * normal;

  // A virtual copy beneath the plane at y = -2.73 forms the reflection.
  if u_material.params0.y > 0.5 {
    let extra = max(0.0, u_material.params0.w - 0.5);
    p.y = -5.46 - p.y - 1.5 * extra - 1.75 * abs(u_material.orbit.z);
  }
  let world = u_model.world_matrix * vec4f(p, 1.0);
  out.position = u_render_state.view_projection * world;
  out.world_position = world.xyz;
  out.normal = normal;
  out.geometry_normal = normal;
  out.uv = in.uv;
  return out;
}

@fragment
fn fs_main(in: VertexOutput) -> FragmentOutput {
  let phase = u_material.params0.x;
  let t = in.uv.x;
  let strand = in.uv.y;
  let p = in.world_position;
  let normal = normalize(in.normal);
  let view = normalize(u_render_state.camera_position - p);
  let mark = fract(0.618034 * strand);
  let weight = pow(0.2 + 0.8 * mark, 2.0);
  let depth = 0.205 + 0.795 * smoothstep(-1.35, 1.15, p.z);

  let hue = 0.5 + 0.40 * sin(0.52 * p.x + 0.32 * sin(phase))
    + 0.13 * sin(3.0 * t + 2.0 * phase + strand * 0.017);
  let aquamarine = vec3f(0.005, 1.05, 0.72);
  let violet = vec3f(0.17, 0.065, 0.95);
  let rose = vec3f(1.1, 0.02, 0.245);
  let cool = mix(aquamarine, violet, smoothstep(0.09, 0.64, hue));
  let color = mix(cool, rose, smoothstep(0.48, 0.93, hue));

  // Broad waves and narrow highlights travel independently along each tube.
  let flow = 0.5 + 0.5 * cos(7.0 * t - 3.0 * phase + 0.090 * strand);
  let spark = pow(0.5 + 0.5 * cos(5.0 * t - 2.0 * phase + mark * 6.283185), 160.0);
  let intensity = (0.058 + 1.53 * weight + 0.83 * flow * flow) * depth;
  let sheen = vec3f(0.98, 0.88, 0.91) * pow(max(0.0, dot(normal, view)), 12.0);
  let light = color * intensity + 0.31 * sheen * weight + 2.8 * spark * (0.22 + color);

  var radiance = light;
  if u_material.params0.y > 0.5 {
    // Match the backdrop at the same pixel and let the lower reflection
    // disappear into it, even when the portrait framing reveals the floor.
    let eye = u_render_state.camera_position;
    let ray = p - eye;
    let q = eye - ray * (eye.z / ray.z);
    let tint = mix(vec3f(0.001, 0.016, 0.033), vec3f(0.032, 0.003, 0.018), smoothstep(-4.0, 4.0, q.x));
    let glow = exp(-0.045 * dot(q.xy, q.xy));
    let glint = exp(-4.0 * (q.y + 2.84) * (q.y + 2.84) - 0.090 * q.x * q.x);
    let floor = vec3f(0.001, 0.002, 0.004) + tint * (glow + 0.98 * glint);
    let distance = max(0.0, -2.73 - p.y);
    radiance = floor + light * (0.33 * exp(-distance * 1.90));
  }
  return pack_fragment_output(vec4f(radiance, 1.0));
}
