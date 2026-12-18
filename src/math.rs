/// parameterless RMSNorm (matches Karpathy's 'F.rms_norm(x, (x.size(-1),))')
pub fn rms_norm(out: &mut [f32], x: &[f32]) {
    let inv_rms = inv_rms(x);
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v * inv_rms;
    }
}

/// in-place RMSNorm, avoiding an extra temporary buffer when the input can be overwritten
pub fn rms_norm_in_place(x: &mut [f32]) {
    let inv_rms = inv_rms(x);
    for v in x.iter_mut() {
        *v *= inv_rms;
    }
}

#[inline]
fn inv_rms(x: &[f32]) -> f32 {
    let sum_sq = sum_squares(x);
    1.0 / (sum_sq / (x.len() as f32) + 1e-6).sqrt()
}

#[inline]
fn sum_squares(x: &[f32]) -> f32 {
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let (chunks, remainder) = x.as_chunks::<4>();
    for c in chunks {
        s0 += c[0] * c[0];
        s1 += c[1] * c[1];
        s2 += c[2] * c[2];
        s3 += c[3] * c[3];
    }
    for &v in remainder {
        s0 += v * v;
    }
    (s0 + s1) + (s2 + s3)
}

/// matrix-vector multiply: W (rows x cols) * x (cols) -> out (rows)
///
/// Dispatches to an AVX2+FMA kernel on x86_64 when available, otherwise a
/// portable scalar kernel that the compiler can auto-vectorise.
pub fn matmul(out: &mut [f32], x: &[f32], w: &[f32], rows: usize, cols: usize) {
    assert!(out.len() >= rows, "output buffer is too small");
    assert!(x.len() >= cols, "input vector is too small");
    assert!(w.len() >= rows * cols, "weight matrix is too small");

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the feature detection above guarantees AVX2 and FMA support,
            // and the asserts above cover every slice access in the kernel.
            unsafe { matmul_avx2(out, x, w, rows, cols) };
            return;
        }
    }
    matmul_scalar(out, x, w, rows, cols);
}

fn matmul_scalar(out: &mut [f32], x: &[f32], w: &[f32], rows: usize, cols: usize) {
    let x = &x[..cols];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        let (x_chunks, x_remainder) = x.as_chunks::<4>();
        let (w_chunks, w_remainder) = row.as_chunks::<4>();
        for (xc, wc) in x_chunks.iter().zip(w_chunks) {
            s0 += xc[0] * wc[0];
            s1 += xc[1] * wc[1];
            s2 += xc[2] * wc[2];
            s3 += xc[3] * wc[3];
        }
        for (&xv, &wv) in x_remainder.iter().zip(w_remainder) {
            s0 += xv * wv;
        }
        out[r] = (s0 + s1) + (s2 + s3);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_avx2(out: &mut [f32], x: &[f32], w: &[f32], rows: usize, cols: usize) {
    use std::arch::x86_64::*;

    let x_ptr = x.as_ptr();
    let w_ptr = w.as_ptr();
    let out_ptr = out.as_mut_ptr();

    // Process four rows at a time so each loaded x vector is reused four times,
    // cutting load-port pressure and providing eight independent FMA chains.
    let mut r = 0usize;
    while r + 4 <= rows {
        let r0 = unsafe { w_ptr.add(r * cols) };
        let r1 = unsafe { w_ptr.add((r + 1) * cols) };
        let r2 = unsafe { w_ptr.add((r + 2) * cols) };
        let r3 = unsafe { w_ptr.add((r + 3) * cols) };

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut b0 = _mm256_setzero_ps();
        let mut b1 = _mm256_setzero_ps();
        let mut c0 = _mm256_setzero_ps();
        let mut c1 = _mm256_setzero_ps();
        let mut d0 = _mm256_setzero_ps();
        let mut d1 = _mm256_setzero_ps();

        let mut k = 0usize;
        while k + 16 <= cols {
            let x0 = unsafe { _mm256_loadu_ps(x_ptr.add(k)) };
            let x1 = unsafe { _mm256_loadu_ps(x_ptr.add(k + 8)) };

            a0 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(r0.add(k)) }, x0, a0);
            a1 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(r0.add(k + 8)) }, x1, a1);
            b0 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(r1.add(k)) }, x0, b0);
            b1 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(r1.add(k + 8)) }, x1, b1);
            c0 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(r2.add(k)) }, x0, c0);
            c1 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(r2.add(k + 8)) }, x1, c1);
            d0 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(r3.add(k)) }, x0, d0);
            d1 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(r3.add(k + 8)) }, x1, d1);
            k += 16;
        }

        let mut s0 = unsafe { hsum256(_mm256_add_ps(a0, a1)) };
        let mut s1 = unsafe { hsum256(_mm256_add_ps(b0, b1)) };
        let mut s2 = unsafe { hsum256(_mm256_add_ps(c0, c1)) };
        let mut s3 = unsafe { hsum256(_mm256_add_ps(d0, d1)) };
        for t in k..cols {
            let xv = unsafe { *x_ptr.add(t) };
            s0 += unsafe { *r0.add(t) } * xv;
            s1 += unsafe { *r1.add(t) } * xv;
            s2 += unsafe { *r2.add(t) } * xv;
            s3 += unsafe { *r3.add(t) } * xv;
        }
        unsafe {
            *out_ptr.add(r) = s0;
            *out_ptr.add(r + 1) = s1;
            *out_ptr.add(r + 2) = s2;
            *out_ptr.add(r + 3) = s3;
        }
        r += 4;
    }
    while r < rows {
        let row = unsafe { w_ptr.add(r * cols) };
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k + 16 <= cols {
            let x0 = unsafe { _mm256_loadu_ps(x_ptr.add(k)) };
            let x1 = unsafe { _mm256_loadu_ps(x_ptr.add(k + 8)) };
            acc0 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(row.add(k)) }, x0, acc0);
            acc1 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(row.add(k + 8)) }, x1, acc1);
            k += 16;
        }
        let mut sum = unsafe { hsum256(_mm256_add_ps(acc0, acc1)) };
        while k < cols {
            sum += unsafe { *row.add(k) * *x_ptr.add(k) };
            k += 1;
        }
        unsafe { *out_ptr.add(r) = sum };
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf = _mm_movehl_ps(shuf, sums);
    let sums = _mm_add_ss(sums, shuf);
    _mm_cvtss_f32(sums)
}

/// dot product of two equal-length slices
#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: feature detection guarantees AVX2+FMA; both slices have equal length.
            return unsafe { dot_avx2(a, b) };
        }
    }
    dot_scalar(a, b)
}

#[inline]
fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let (a_chunks, a_remainder) = a[..n].as_chunks::<4>();
    let (b_chunks, b_remainder) = b[..n].as_chunks::<4>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
    }
    for (&av, &bv) in a_remainder.iter().zip(b_remainder) {
        s0 += av * bv;
    }
    (s0 + s1) + (s2 + s3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = unsafe { _mm256_loadu_ps(a_ptr.add(i)) };
        let a1 = unsafe { _mm256_loadu_ps(a_ptr.add(i + 8)) };
        let b0 = unsafe { _mm256_loadu_ps(b_ptr.add(i)) };
        let b1 = unsafe { _mm256_loadu_ps(b_ptr.add(i + 8)) };
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let av = unsafe { _mm256_loadu_ps(a_ptr.add(i)) };
        let bv = unsafe { _mm256_loadu_ps(b_ptr.add(i)) };
        acc0 = _mm256_fmadd_ps(av, bv, acc0);
        i += 8;
    }
    let mut sum = unsafe { hsum256(_mm256_add_ps(acc0, acc1)) };
    while i < n {
        sum += unsafe { *a_ptr.add(i) * *b_ptr.add(i) };
        i += 1;
    }
    sum
}

/// numerically stable Softmax in-place
pub fn softmax(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max_val = x[0];
    for &v in &x[1..] {
        if v > max_val {
            max_val = v;
        }
    }
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    let inv_sum = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv_sum;
    }
}

/// Rotary Position Embeddings (RoPE) using nanochat's split-half layout
pub fn apply_rope(vec: &mut [f32], pos: usize, n_heads: usize, head_dim: usize) {
    let half_dim = head_dim / 2;
    if half_dim == 0 {
        return;
    }
    // The rotation angle for a given feature pair i is identical across all heads,
    // so compute the transcendental functions once per pair instead of per head.
    for i in 0..half_dim {
        let freq = 1.0 / 10000.0_f32.powf((2 * i) as f32 / (head_dim as f32));
        let theta = (pos as f32) * freq;
        let (sin, cos) = theta.sin_cos();

        for h in 0..n_heads {
            let head_offset = h * head_dim;
            let x0 = vec[head_offset + i];
            let x1 = vec[head_offset + i + half_dim];
            vec[head_offset + i] = x0 * cos - x1 * sin;
            vec[head_offset + i + half_dim] = x0 * sin + x1 * cos;
        }
    }
}

/// per-head RMS normalisation applied to Queries and Keys after RoPE
pub fn qk_norm(vec: &mut [f32], n_heads: usize, head_dim: usize) {
    for h in 0..n_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        let inv = inv_rms(head);
        for v in head.iter_mut() {
            *v *= inv;
        }
    }
}
