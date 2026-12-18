// Vectorised variant of matvec_scalar: weights and inputs are read as vec4<f32>,
// cutting the number of load instructions per dot product by four.
//
// The Rust side substitutes {{WG}} with the autotuned workgroup size (64, 128 or 256).
// It is only used when dim, hidden_dim and every matrix width are multiples of four;
// otherwise the scalar-load kernel is selected.
//
// Uniform fields (vec4 units where applicable):
//   p.a = rows              p.b = cols / 4
//   p.c = weight offset / 4 p.d = output offset (f32 elements)
//   p.e = input offset / 4  p.f = grid width (workgroups along x)

struct Params {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    g: u32,
    h: u32,
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

var<workgroup> reduce: array<f32, {{WG}}>;

@compute @workgroup_size({{WG}})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.x + wid.y * p.f;
    if (row >= p.a) {
        return;
    }

    let base = p.c + row * p.b;
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var k = lid.x; k < p.b; k = k + {{WG}}u) {
        acc = acc + x_buf[p.e + k] * w_buf[base + k];
    }

    reduce[lid.x] = acc.x + acc.y + acc.z + acc.w;
    workgroupBarrier();

    var stride = {{WG}}u / 2u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            reduce[lid.x] = reduce[lid.x] + reduce[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }

    if (lid.x == 0u) {
        out_buf[p.d + row] = reduce[0];
    }
}
