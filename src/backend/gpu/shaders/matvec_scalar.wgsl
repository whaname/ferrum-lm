// Matrix-vector multiply for the portable GPU backend.
//
// The Rust side substitutes {{WG}} with the autotuned workgroup size (64, 128 or 256).
// One workgroup computes one output row: threads stride over the columns of the weight
// matrix and reduce their partial dot products in workgroup memory.
//
// Uniform fields:
//   p.a = rows              p.b = cols
//   p.c = weight offset     p.d = output offset
//   p.e = input offset      p.f = grid width (workgroups along x)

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
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> w_buf: array<f32>;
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
    var sum = 0.0;
    for (var k = lid.x; k < p.b; k = k + {{WG}}u) {
        sum = sum + x_buf[p.e + k] * w_buf[base + k];
    }

    reduce[lid.x] = sum;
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
