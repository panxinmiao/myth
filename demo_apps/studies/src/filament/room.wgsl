// Project the light pools onto a plane through the center of the sculpture.
@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
  var out: VertexOutput;
  let pos = u_model.world_matrix * vec4f(in.position.xyz, 1.0);
  out.position = u_render_state.view_projection * pos;
  out.world_position = pos.xyz;
  out.normal = in.normal;
  out.geometry_normal = in.normal;
  out.uv = in.uv;
  return out;
}

@fragment
fn fs_main(in: VertexOutput) -> FragmentOutput {
  let eye = u_render_state.camera_position;
  let ray = in.world_position - eye;
  let p = eye - ray * (eye.z / ray.z);
  let floor = smoothstep(0.0, 0.6, -p.y);
  let tint = mix(vec3f(0.001, 0.016, 0.033), vec3f(0.032, 0.003, 0.018), smoothstep(-4.0, 4.0, p.x));
  let glow = exp(-0.045 * dot(p.xy, p.xy));
  let glint = exp(-4.0 * (p.y + 2.84) * (p.y + 2.84) - 0.090 * p.x * p.x);
  let color = vec3f(0.001, 0.002, 0.004) + tint * (glow + 0.98 * floor * glint);
  return pack_fragment_output(vec4f(color, 1.0));
}
