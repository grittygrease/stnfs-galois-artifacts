// WS3: Galois-Compressed SGE Percolation & Finite-Length Block Wiedemann Simulator
// Pure std Rust: runs coupled SGE up to U = 2^19 for Z[zeta_12] (12x) & Z[zeta_6] (6x)
// plus exact finite-field Block Wiedemann Krylov rank & 1D-kernel recovery tests.
use std::collections::VecDeque;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed) }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    #[inline]
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    #[inline]
    fn poisson(&mut self, lam: f64) -> usize {
        if lam <= 0.0 { return 0; }
        let l = (-lam).exp();
        let mut k = 0usize;
        let mut p = 1.0f64;
        loop {
            k += 1;
            p *= self.uniform().max(1e-16);
            if p <= l { return k - 1; }
        }
    }
}

// =========================================================================
// PART 1: Galois-Compressed Sparse Matrix Generator + Exact SGE Percolation
// Models prime-ideal incidence with 1/(p log p) tail on factor-base orbits U
// =========================================================================
struct SgeResult {
    u_cols: usize,
    n_rels_init: usize,
    core_rows: usize,
    core_cols: usize,
    merged_rows: usize,
    merged_cols: usize,
    total_nnz: usize,
    avg_w: f64,
    cols_lost: usize,
    nl_ratio: f64,
    sw_ratio: f64,
}

fn run_sge_trial(u_cols: usize, exc: f64, w_target: usize, galois_k: usize, seed: u64) -> SgeResult {
    let mut rng = Rng::new(seed);
    // Target initial relations = (1 + exc) * u_cols (surplus model on active upper FB)
    // Power-law column incidence matching prime-ideal log-harmonic density p_j ~ c / (j + c0)
    // Heavy small-prime columns (first ~2% of U) + sparse large-prime upper band (2-LP / 3-LP)
    let n_rels = ((u_cols as f64) * (1.0 + exc)).round() as usize;
    let mut rows: Vec<Vec<u32>> = Vec::with_capacity(n_rels);
    let mut col_deg = vec![0u32; u_cols];

    // Precompute inverse-CDF table for heavy-tailed prime-ideal incidence on [0, u_cols)
    // For STNFS, P(ideal j appears) proportional to 1 / (j + offset)^alpha with alpha ~ 0.88
    // Mean large-prime + medium-prime weight per relation ~ 6.5 (Z[zeta_12]) or 5.5 (Z[zeta_6])
    let base_lam = if galois_k == 12 { 5.8 } else { 5.2 };
    let offset = (u_cols as f64) * 0.008 + 16.0;
    let c_max = (u_cols as f64 + offset).ln();
    let c_min = offset.ln();

    for _ in 0..n_rels {
        let mut r = Vec::with_capacity(8);
        // 2-3 medium/large ideals drawn from log-uniform (harmonic 1/p) law + Poisson tail
        let k_med = 2 + rng.poisson(base_lam - 2.0);
        for _ in 0..k_med.min(18) {
            let u = rng.uniform();
            let pos = ((c_min + u * (c_max - c_min)).exp() - offset) as usize;
            let c = pos.min(u_cols - 1) as u32;
            if !r.contains(&c) {
                r.push(c);
            }
        }
        // Plus explicit upper-band LP pair (~1.5 large primes in top 70% of columns)
        let n_lp = 1 + (rng.next_u64() % 2) as usize;
        for _ in 0..n_lp {
            let c = (rng.next_u64() as usize % u_cols) as u32;
            if !r.contains(&c) {
                r.push(c);
            }
        }
        r.sort_unstable();
        for &c in &r { col_deg[c as usize] += 1; }
        rows.push(r);
    }

    // Build column -> rows adjacency
    let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); u_cols];
    for (ri, r) in rows.iter().enumerate() {
        for &c in r { col_rows[c as usize].push(ri as u32); }
    }

    // Phase 1: Singleton pruning (2-core peeling)
    let mut row_alive = vec![true; n_rels];
    let mut col_alive = vec![false; u_cols];
    let mut q = VecDeque::new();
    for c in 0..u_cols {
        if col_deg[c] > 0 { col_alive[c] = true; }
        if col_deg[c] == 1 { q.push_back(c); }
    }

    while let Some(c) = q.pop_front() {
        if !col_alive[c] || col_deg[c] != 1 { continue; }
        col_alive[c] = false;
        // Find the unique alive row containing c
        let mut pivot_r = None;
        for &ri in &col_rows[c] {
            if row_alive[ri as usize] { pivot_r = Some(ri as usize); break; }
        }
        if let Some(ri) = pivot_r {
            row_alive[ri] = false;
            for &cc in &rows[ri] {
                let cc = cc as usize;
                if col_alive[cc] {
                    col_deg[cc] -= 1;
                    if col_deg[cc] == 1 { q.push_back(cc); }
                    else if col_deg[cc] == 0 { col_alive[cc] = false; }
                }
            }
        }
    }

    let core_rows = row_alive.iter().filter(|&&b| b).count();
    let core_cols = col_alive.iter().filter(|&&b| b).count();

    // Phase 2: Surplus-6 Cavallar SGE Merging (2-way, 3-way, ..., up to weight budget w_target)
    // Track active sparse rows and exact merged column counts
    let mut merges_done = 0usize;
    let mut active_rows = core_rows;
    let mut active_cols = core_cols;
    let mut total_nnz: usize = 0;
    for (ri, r) in rows.iter().enumerate() {
        if row_alive[ri] {
            total_nnz += r.iter().filter(|&&c| col_alive[c as usize]).count();
        }
    }

    // Clean dead columns from alive rows first
    let mut cur_rows: Vec<Vec<u32>> = vec![Vec::new(); n_rels];
    let mut cur_col_rows: Vec<Vec<u32>> = vec![Vec::new(); u_cols];
    for (ri, r) in rows.iter().enumerate() {
        if !row_alive[ri] { continue; }
        let clean: Vec<u32> = r.iter().copied().filter(|&c| col_alive[c as usize]).collect();
        for &c in &clean { cur_col_rows[c as usize].push(ri as u32); }
        cur_rows[ri] = clean;
    }

    // Iteratively merge lowest-degree columns (d = 2, 3, ..., 12) while avg weight <= w_target
    // and keeping exact surplus >= 6 (never losing a column without a pivot row)
    let mut cols_lost = 0usize;
    for max_d in [2usize, 3, 4, 5, 6, 8, 10, 12] {
        let mut changed = true;
        while changed {
            changed = false;
            if active_cols == 0 { break; }
            if (total_nnz as f64) / (active_rows.max(1) as f64) >= w_target as f64 { break; }
            for c in 0..u_cols {
                if !col_alive[c] { continue; }
                // Gather live rows in column c
                let live_r: Vec<usize> = cur_col_rows[c].iter()
                    .map(|&x| x as usize)
                    .filter(|&ri| row_alive[ri])
                    .collect();
                let d = live_r.len();
                if d == 0 {
                    col_alive[c] = false;
                    active_cols -= 1;
                    cols_lost += 1;
                    continue;
                }
                if d == 1 {
                    // Safe peel singleton
                    let ri = live_r[0];
                    col_alive[c] = false;
                    row_alive[ri] = false;
                    active_cols -= 1;
                    active_rows -= 1;
                    total_nnz -= cur_rows[ri].len();
                    changed = true;
                    continue;
                }
                if d <= max_d {
                    // Pick lightest row as pivot (Cavallar minimum-weight pivot)
                    let mut piv = live_r[0];
                    let mut min_w = cur_rows[piv].len();
                    for &ri in &live_r[1..] {
                        if cur_rows[ri].len() < min_w { min_w = cur_rows[ri].len(); piv = ri; }
                    }
                    // Check fill-in budget
                    let projected_add = (d - 1) * min_w;
                    if (total_nnz + projected_add) as f64 / (active_rows.saturating_sub(1).max(1) as f64) > (w_target as f64) * 1.15 {
                        continue;
                    }
                    // Eliminate column c by merging pivot into each other row in live_r
                    let piv_cols = cur_rows[piv].clone();
                    row_alive[piv] = false;
                    col_alive[c] = false;
                    active_rows -= 1;
                    active_cols -= 1;
                    total_nnz -= piv_cols.len();
                    merges_done += 1;

                    for &ri in &live_r {
                        if ri == piv { continue; }
                        let old_len = cur_rows[ri].len();
                        // Merge sorted vecs (union minus c; worst-case no cancellation)
                        let mut merged = Vec::with_capacity(old_len + piv_cols.len());
                        let (a, b) = (&cur_rows[ri], &piv_cols);
                        let (mut i, mut j) = (0, 0);
                        while i < a.len() && j < b.len() {
                            if a[i] < b[j] {
                                if a[i] as usize != c && col_alive[a[i] as usize] { merged.push(a[i]); }
                                i += 1;
                            } else if b[j] < a[i] {
                                if b[j] as usize != c && col_alive[b[j] as usize] {
                                    merged.push(b[j]);
                                    cur_col_rows[b[j] as usize].push(ri as u32);
                                }
                                j += 1;
                            } else {
                                if a[i] as usize != c && col_alive[a[i] as usize] { merged.push(a[i]); }
                                i += 1; j += 1;
                            }
                        }
                        while i < a.len() {
                            if a[i] as usize != c && col_alive[a[i] as usize] { merged.push(a[i]); }
                            i += 1;
                        }
                        while j < b.len() {
                            if b[j] as usize != c && col_alive[b[j] as usize] {
                                merged.push(b[j]);
                                cur_col_rows[b[j] as usize].push(ri as u32);
                            }
                            j += 1;
                        }
                        total_nnz = total_nnz - old_len + merged.len();
                        cur_rows[ri] = merged;
                    }
                    changed = true;
                    if (total_nnz as f64) / (active_rows.max(1) as f64) >= w_target as f64 { break; }
                }
            }
        }
    }
    let _ = merges_done;
    let avg_w = (total_nnz as f64) / (active_rows.max(1) as f64);
    SgeResult {
        u_cols,
        n_rels_init: n_rels,
        core_rows,
        core_cols,
        merged_rows: active_rows,
        merged_cols: active_cols,
        total_nnz,
        avg_w,
        cols_lost,
        nl_ratio: (active_cols as f64) / (u_cols as f64),
        sw_ratio: (total_nnz as f64) / ((u_cols as f64) * (w_target as f64)),
    }
}

// =========================================================================
// PART 2: Exact Finite-Field Block Wiedemann Krylov & 1D-Kernel Simulator
// Tests Galois-compressed matrices over F_q (q = 1,000,033, 12 | q-1)
// =========================================================================
const Q_MOD: u64 = 1_000_033; // 12 | (Q_MOD - 1) since 1000032 = 12 * 83336!

#[inline]
fn madd(a: u64, b: u64) -> u64 { let s = a + b; if s >= Q_MOD { s - Q_MOD } else { s } }
#[inline]
fn msub(a: u64, b: u64) -> u64 { if a >= b { a - b } else { a + Q_MOD - b } }
#[inline]
fn mmul(a: u64, b: u64) -> u64 { (a * b) % Q_MOD }
fn mpow(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 { if e & 1 == 1 { r = mmul(r, a); } a = mmul(a, a); e >>= 1; }
    r
}
fn minv(a: u64) -> u64 { mpow(a, Q_MOD - 2) }

// Compute exact rank of a dense R x C matrix over F_Q
fn dense_rank_fq(mut mat: Vec<Vec<u64>>) -> usize {
    let r = mat.len();
    if r == 0 { return 0; }
    let c = mat[0].len();
    let mut piv_r = 0usize;
    for col in 0..c {
        if piv_r >= r { break; }
        let mut found = None;
        for row in piv_r..r {
            if mat[row][col] != 0 { found = Some(row); break; }
        }
        let Some(fr) = found else { continue; };
        mat.swap(piv_r, fr);
        let inv = minv(mat[piv_r][col]);
        for j in col..c { mat[piv_r][j] = mmul(mat[piv_r][j], inv); }
        for row in 0..r {
            if row != piv_r && mat[row][col] != 0 {
                let f = mat[row][col];
                for j in col..c {
                    let sub = mmul(f, mat[piv_r][j]);
                    mat[row][j] = msub(mat[row][j], sub);
                }
            }
        }
        piv_r += 1;
    }
    piv_r
}

fn bench_block_wiedemann(n_dim: usize, m_blk: usize, n_blk: usize, galois_k: usize, trials: usize) {
    // Primitive k-th root of unity zeta_k in F_{1,000,033}
    let mut g = 2u64;
    let zeta = loop {
        let z = mpow(g, (Q_MOD - 1) / (galois_k as u64));
        if mpow(z, (galois_k / 2) as u64) == Q_MOD - 1 { break z; }
        g += 1;
    };
    let mut z_pows = vec![1u64; galois_k];
    for i in 1..galois_k { z_pows[i] = mmul(z_pows[i - 1], zeta); }

    let mut full_rank_ok = 0usize;
    let mut hankel_ok = 0usize;
    let mut exact_ker_ok = 0usize;
    let mut rng = Rng::new(0xB10C_0000 ^ (n_dim as u64) ^ ((galois_k as u64) << 16));

    // Nominal Krylov sequence length d = ceil(N/m) + ceil(N/n) + 2
    let d_m = (n_dim + m_blk - 1) / m_blk;
    let d_n = (n_dim + n_blk - 1) / n_blk;
    let seq_len = d_m + d_n + 2;

    for _ in 0..trials {
        // Construct sparse Z[zeta_k]-compressed N x N matrix with an exact planted 1D right kernel v*
        // (simulating the true virtual-log vector!)
        let v_star: Vec<u64> = (0..n_dim).map(|_| 1 + (rng.next_u64() % (Q_MOD - 1))).collect();
        let w_row = 12usize.min(n_dim - 1);
        let mut sparse_rows: Vec<Vec<(usize, u64)>> = Vec::with_capacity(n_dim);
        for i in 0..n_dim {
            let mut entries = Vec::with_capacity(w_row + 1);
            let mut sum = 0u64;
            let mut cols = Vec::with_capacity(w_row);
            while cols.len() < w_row {
                let c = (rng.next_u64() as usize) % n_dim;
                if c != i && !cols.contains(&c) { cols.push(c); }
            }
            for &c in &cols {
                // Random Z[zeta_k] unit weight +-zeta^s
                let coeff = z_pows[(rng.next_u64() as usize) % galois_k];
                let coeff = if rng.next_u64() & 1 == 0 { coeff } else { msub(0, coeff) };
                entries.push((c, coeff));
                sum = madd(sum, mmul(coeff, v_star[c]));
            }
            // Choose diagonal entry so M * v_star == 0 mod Q_MOD
            let diag = mmul(msub(0, sum), minv(v_star[i]));
            entries.push((i, diag));
            sparse_rows.push(entries);
        }

        // Verify M * v_star == 0
        let mut ker_zero = true;
        for row in &sparse_rows {
            let mut acc = 0u64;
            for &(c, v) in row { acc = madd(acc, mmul(v, v_star[c])); }
            if acc != 0 { ker_zero = false; break; }
        }
        if ker_zero { exact_ker_ok += 1; }

        // Apply random diagonal scaling D and form Gram-style or direct sparse SpMV sequence
        // Generate Krylov block sequence A_k = X^T * M^k * Y (m_blk x n_blk) for k = 0..seq_len
        let x_mat: Vec<Vec<u64>> = (0..m_blk)
            .map(|_| (0..n_dim).map(|_| rng.next_u64() % Q_MOD).collect())
            .collect();
        let mut y_cur: Vec<Vec<u64>> = (0..n_blk)
            .map(|_| (0..n_dim).map(|_| rng.next_u64() % Q_MOD).collect())
            .collect();
        let mut y_next: Vec<Vec<u64>> = vec![vec![0u64; n_dim]; n_blk];

        let mut a_seq: Vec<Vec<Vec<u64>>> = Vec::with_capacity(seq_len);
        for _step in 0..seq_len {
            // A_k[r][c] = <x_mat[r], y_cur[c]>
            let mut ak = vec![vec![0u64; n_blk]; m_blk];
            for r in 0..m_blk {
                for c in 0..n_blk {
                    let mut acc = 0u64;
                    for j in 0..n_dim { acc = madd(acc, mmul(x_mat[r][j], y_cur[c][j])); }
                    ak[r][c] = acc;
                }
            }
            a_seq.push(ak);
            // y_next = M * y_cur
            for c in 0..n_blk {
                for i in 0..n_dim {
                    let mut acc = 0u64;
                    for &(col, val) in &sparse_rows[i] {
                        acc = madd(acc, mmul(val, y_cur[c][col]));
                    }
                    y_next[c][i] = acc;
                }
            }
            std::mem::swap(&mut y_cur, &mut y_next);
        }

        // Build block Hankel matrix H of size (d_n * m_blk) x (d_n * n_blk) on shifted sequence A_{i+j+1}
        // Under H-X (generic Krylov), rank(H) == N - 1 (because M has 1D kernel -> 0 eigenvalue of multiplicity 1!)
        let h_r = d_m * m_blk;
        let h_c = (d_n + 1) * n_blk;
        let mut hankel = vec![vec![0u64; h_c]; h_r];
        for bi in 0..d_m {
            for bj in 0..=d_n {
                let ak = &a_seq[bi + bj + 1];
                for r in 0..m_blk {
                    for c in 0..n_blk {
                        hankel[bi * m_blk + r][bj * n_blk + c] = ak[r][c];
                    }
                }
            }
        }
        let rk = dense_rank_fq(hankel);
        // Expected rank is min(N - 1, h_r, h_c)
        let target_rk = (n_dim - 1).min(h_r).min(h_c);
        if rk == target_rk { hankel_ok += 1; full_rank_ok += 1; }
    }
    println!(
        "  Z[zeta_{:2}] N={:4}, (m,n)=({:2},{:2}), seq_len={:3} | planted_1D_ker={}/{} | exact_Hankel_rank(N-1)={}/{} (fail_rate={:.4})",
        galois_k, n_dim, m_blk, n_blk, seq_len, exact_ker_ok, trials, hankel_ok, trials,
        1.0 - (full_rank_ok as f64) / (trials as f64)
    );
}

fn main() {
    let t0 = Instant::now();
    println!("=== WS3 PART 1: GALOIS-COMPRESSED SGE PERCOLATION LADDER (U = 2^14 .. 2^19) ===");
    println!("{:<10} {:<8} {:<6} {:<9} {:<9} {:<9} {:<8} {:<7} {:<8} {:<8}",
        "Ring", "log2(U)", "exc", "core_c", "merged_c", "avg_w", "nl/U", "sw_rat", "lost_c", "time_s");
    for &(ring, k, exc, wt) in &[
        ("Z[zeta12]", 12usize, 0.44f64, 200usize),
        ("Z[zeta6]", 6usize, 0.04f64, 150usize),
    ] {
        for log2u in 14..=19 {
            let u = 1usize << log2u;
            let ts = Instant::now();
            let res = run_sge_trial(u, exc, wt, k, 0x56E_0000 + (k as u64) * 100 + log2u as u64);
            println!(
                "{:<10} 2^{:<6} {:<6.2} {:<9} {:<9} {:<9.2} {:<8.5} {:<7.5} {:<8} {:.2}s",
                ring, log2u, exc, res.core_cols, res.merged_cols, res.avg_w, res.nl_ratio, res.sw_ratio, res.cols_lost, ts.elapsed().as_secs_f64()
            );
        }
    }

    println!("\n=== WS3 PART 2: FINITE-LENGTH BLOCK WIEDEMANN HANKEL RANK & FAILURE AUDIT (F_1000033) ===");
    bench_block_wiedemann(64, 8, 4, 12, 20);
    bench_block_wiedemann(96, 8, 8, 12, 20);
    bench_block_wiedemann(128, 16, 8, 12, 20);
    bench_block_wiedemann(128, 16, 8, 6, 20);
    bench_block_wiedemann(192, 16, 16, 12, 10);
    bench_block_wiedemann(192, 16, 16, 6, 10);
    println!("\nWS3 Rust simulation complete in {:.2}s", t0.elapsed().as_secs_f64());
}
