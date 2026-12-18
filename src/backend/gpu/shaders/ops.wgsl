// Small transformer ops for the portable GPU backend.
// Every entry point uses one 128-thread workgroup where a reduction is needed.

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
@group(0) @binding(1) var<storage, read> in0: array<f32>;
@group(0) @binding(2) var<storage, read> in1: array<f32>;
@group(0) @binding(3) var<storage, read_write> out0: array<f32>;

var<workgroup> red: array<f32, 128>;

fn reduce_sum(lid: u32, value: f32) -> f32 {
    workgroupBarrier();
    red[lid] = value;
    workgroupBarrier();
    var stride = 64u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    return red[0];
}

fn reduce_max(lid: u32, value: f32) -> f32 {
    workgroupBarrier();
    red[lid] = value;
    workgroupBarrier();
    var stride = 64u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = max(red[lid], red[lid + stride]);
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    return red[0];
}

// out0[dst..dst+n] = in0[src..src+n]
// p.a = dim, p.b = source offset, p.c = destination offset
@compute @workgroup_size(128)
fn embed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.a) {
        return;
    }
    out0[p.c + i] = in0[p.b + i];
}

// out0 = in0, RMS-normalised without learned weights (epsilon 1e-6)
// p.a = n, p.b = input offset, p.c = output offset
@compute @workgroup_size(128)
fn rms_norm(@builtin(local_invocation_id) lid: vec3<u32>) {
    var sq = 0.0;
    for (var i = lid.x; i < p.a; i = i + 128u) {
        let v = in0[p.b + i];
        sq = sq + v * v;
    }
    let sum_sq = reduce_sum(lid.x, sq);
    let inv = inverseSqrt(sum_sq / f32(p.a) + 1e-6);
    for (var i = lid.x; i < p.a; i = i + 128u) {
        out0[p.c + i] = in0[p.b + i] * inv;
    }
}

// out0[dst..] += in0[src..]
// p.a = n, p.b = destination offset, p.c = source offset
@compute @workgroup_size(128)
fn add_residual(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.a) {
        return;
    }
    let at = p.b + i;
    out0[at] = out0[at] + in0[p.c + i];
}

// in-place ReLU^2: out0 = max(out0, 0)^2
// p.a = n, p.b = offset
@compute @workgroup_size(128)
fn relu2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.a) {
        return;
    }
    let at = p.b + i;
    let relu = max(out0[at], 0.0);
    out0[at] = relu * relu;
}

// in-place logit softcap: out0 = 15 * tanh(out0 / 15)
// p.a = n, p.b = offset
@compute @workgroup_size(128)
fn softcap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.a) {
        return;
    }
    let at = p.b + i;
    let v = out0[at] / 15.0;
    // tanh(v) written with exp so the shader only relies on exp, which every backend has.
    let e = exp(2.0 * clamp(v, -20.0, 20.0));
    out0[at] = 15.0 * (e - 1.0) / (e + 1.0);
}

// split-half RoPE, in place, all heads
// out0 = tensor, p.a = tensor offset, p.b = position, p.c = n_heads, p.d = head_dim
@compute @workgroup_size(128)
fn rope(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dim = p.d / 2u;
    let total = p.c * half_dim;
    let idx = gid.x;
    if (idx >= total || half_dim == 0u) {
        return;
    }
    let h = idx / half_dim;
    let i = idx % half_dim;
    let base = p.a + h * p.d;
    let freq = 1.0 / pow(10000.0, f32(2u * i) / f32(p.d));
    let theta = f32(p.b) * freq;
    let s = sin(theta);
    let c = cos(theta);
    let x0 = out0[base + i];
    let x1 = out0[base + i + half_dim];
    out0[base + i] = x0 * c - x1 * s;
    out0[base + i + half_dim] = x0 * s + x1 * c;
}

// per-head RMSNorm after RoPE, in place
// out0 = tensor, p.a = tensor offset, p.b = n_heads, p.c = head_dim
@compute @workgroup_size(128)
fn qk_norm(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wid.x;
    if (h >= p.b) {
        return;
    }
    let base = p.a + h * p.c;
    var sq = 0.0;
    for (var i = lid.x; i < p.c; i = i + 128u) {
        let v = out0[base + i];
        sq = sq + v * v;
    }
    let sum_sq = reduce_sum(lid.x, sq);
    let inv = inverseSqrt(sum_sq / f32(p.c) + 1e-6);
    for (var i = lid.x; i < p.c; i = i + 128u) {
        out0[base + i] = out0[base + i] * inv;
    }
}

// GQA attention scores for one query position.
// in0 = queries, in1 = key cache, out0 = scores [n_heads, max_seq_len]
// p.a = n_heads, p.b = n_kv_heads, p.c = head_dim, p.d = max_seq_len,
// p.e = key-cache layer offset, p.f = count (pos + 1)
// Grid: (count, n_heads, 1); workgroup x = position, y = head.
@compute @workgroup_size(128)
fn attn_scores(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = wid.x;
    let head = wid.y;
    if (t >= p.f || head >= p.a) {
        return;
    }
    let kv_dim = p.b * p.c;
    let kv_mul = p.a / p.b;
    let kv_h = head / kv_mul;
    let q_base = head * p.c;
    let k_base = p.e + t * kv_dim + kv_h * p.c;
    var partial = 0.0;
    for (var d = lid.x; d < p.c; d = d + 128u) {
        partial = partial + in0[q_base + d] * in1[k_base + d];
    }
    let dot = reduce_sum(lid.x, partial);
    if (lid.x == 0u) {
        out0[head * p.d + t] = dot * inverseSqrt(f32(p.c));
    }
}

// Softmax over 0..count in place for each head.
// out0 = scores [n_heads, max_seq_len], p.a = count, p.b = max_seq_len
// Grid: (n_heads, 1, 1).
@compute @workgroup_size(128)
fn attn_softmax(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let base = wid.x * p.b;
    var local_max = -1.0e30;
    for (var t = lid.x; t < p.a; t = t + 128u) {
        local_max = max(local_max, out0[base + t]);
    }
    let m = reduce_max(lid.x, local_max);

    var local_sum = 0.0;
    for (var t = lid.x; t < p.a; t = t + 128u) {
        let e = exp(out0[base + t] - m);
        out0[base + t] = e;
        local_sum = local_sum + e;
    }
    let total = reduce_sum(lid.x, local_sum);
    let inv = 1.0 / total;
    for (var t = lid.x; t < p.a; t = t + 128u) {
        out0[base + t] = out0[base + t] * inv;
    }
}

// Weighted sum of cached values for each head.
// in0 = scores, in1 = value cache, out0 = attention output
// p.a = n_heads, p.b = n_kv_heads, p.c = head_dim, p.d = max_seq_len,
// p.e = value-cache layer offset, p.f = count (pos + 1)
// Grid: (n_heads, 1, 1).
@compute @workgroup_size(128)
fn attn_pv(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wid.x;
    if (head >= p.a) {
        return;
    }
    let kv_dim = p.b * p.c;
    let kv_mul = p.a / p.b;
    let kv_h = head / kv_mul;
    let score_base = head * p.d;
    let out_base = head * p.c;
    for (var d = lid.x; d < p.c; d = d + 128u) {
        var acc = 0.0;
        for (var t = 0u; t < p.f; t = t + 1u) {
            let v = in1[p.e + t * kv_dim + kv_h * p.c + d];
            acc = acc + in0[score_base + t] * v;
        }
        out0[out_base + d] = acc;
    }
}
