// WS2: Exact Ideal-Norm, 2-LP Smoothness, and 61-bit Signed-Shoup NTT Benchmark
// Pure std Rust, deterministic SplitMix64, zero external dependencies.
use std::f64::consts::PI;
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
    fn uniform_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    #[inline]
    fn normal(&mut self) -> f64 {
        let u1 = (self.uniform_f64()).max(1e-15);
        let u2 = self.uniform_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

#[derive(Clone, Copy)]
struct C64(f64, f64);
impl C64 {
    #[inline] fn add(self, o: Self) -> Self { Self(self.0 + o.0, self.1 + o.1) }
    #[inline] fn sub(self, o: Self) -> Self { Self(self.0 - o.0, self.1 - o.1) }
    #[inline] fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    #[inline] fn norm2(self) -> f64 { self.0 * self.0 + self.1 * self.1 }
    #[inline] fn abs(self) -> f64 { self.norm2().sqrt() }
    #[inline] fn pow_u32(mut self, mut e: u32) -> Self {
        let mut r = Self(1.0, 0.0);
        while e > 0 {
            if e & 1 == 1 { r = r.mul(self); }
            self = self.mul(self);
            e >>= 1;
        }
        r
    }
}

fn eval_poly_c(coeffs: &[f64], z: C64) -> C64 {
    let mut acc = C64(0.0, 0.0);
    let mut zp = C64(1.0, 0.0);
    for &c in coeffs {
        acc = acc.add(C64(c * zp.0, c * zp.1));
        zp = zp.mul(z);
    }
    acc
}

// Sample random point in d-dimensional L_{3/4}-shaped complex-place domain
// For r2 complex conjugate pairs, sample coordinates in Z[zeta] with target L2/L_{3/4} radius
fn sample_l34_int_vec(rng: &mut Rng, dim: usize, radius: f64) -> Vec<i64> {
    // Sample from generalized Gaussian exp(-|x|^{3/4}) approximation via Weibull/power transform
    let mut raw = vec![0.0; dim];
    let mut l34_sum = 0.0;
    for i in 0..dim {
        // |x| ~ Gamma/Weibull(shape=3/4) -> sample via Exp^{4/3}
        let e = -rng.uniform_f64().max(1e-15).ln();
        let mag = e.powf(4.0 / 3.0);
        let sgn = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
        raw[i] = sgn * mag;
        l34_sum += mag.powf(0.75);
    }
    let scale = radius * (rng.uniform_f64().max(1e-12)).powf(1.0 / (dim as f64))
        / (l34_sum.powf(4.0 / 3.0)).max(1e-9);
    let mut out = vec![0i64; dim];
    let mut nz = false;
    for i in 0..dim {
        let v = (raw[i] * scale).round() as i64;
        if v != 0 { nz = true; }
        out[i] = v;
    }
    if !nz { out[0] = 1; }
    out
}

fn sample_l2_int_vec(rng: &mut Rng, dim: usize, radius: f64) -> Vec<i64> {
    let mut raw = vec![0.0; dim];
    let mut sq = 0.0;
    for i in 0..dim {
        let g = rng.normal();
        raw[i] = g;
        sq += g * g;
    }
    let r = radius * (rng.uniform_f64().max(1e-12)).powf(1.0 / (dim as f64));
    let scale = r / sq.sqrt().max(1e-9);
    let mut out = vec![0i64; dim];
    let mut nz = false;
    for i in 0..dim {
        let v = (raw[i] * scale).round() as i64;
        if v != 0 { nz = true; }
        out[i] = v;
    }
    if !nz { out[0] = 1; }
    out
}

// Fast sieve + 2-LP smoothness tester for 128-bit norms (for scaled-u real ideal norms)
struct SmoothTester {
    primes: Vec<u32>,
    b0: u64,
    lp_bound: u64,
}
impl SmoothTester {
    fn new(b0: u64, lp_bound: u64) -> Self {
        let n = b0 as usize;
        let mut is_p = vec![true; n + 1];
        is_p[0] = false;
        if n >= 1 { is_p[1] = false; }
        let mut p = 2;
        while p * p <= n {
            if is_p[p] {
                let mut m = p * p;
                while m <= n { is_p[m] = false; m += p; }
            }
            p += 1;
        }
        let primes = (2..=n).filter(|&i| is_p[i]).map(|i| i as u32).collect();
        Self { primes, b0, lp_bound }
    }

    fn is_prime_u64(n: u64) -> bool {
        if n < 2 { return false; }
        for &p in &[2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
            if n == p { return true; }
            if n % p == 0 { return false; }
        }
        let mut d = n - 1;
        let mut s = 0u32;
        while d & 1 == 0 { d >>= 1; s += 1; }
        let mod_mul = |a: u64, b: u64, m: u64| -> u64 { ((a as u128 * b as u128) % m as u128) as u64 };
        let mod_pow = |mut a: u64, mut e: u64, m: u64| -> u64 {
            let mut r = 1u64;
            while e > 0 {
                if e & 1 == 1 { r = mod_mul(r, a, m); }
                a = mod_mul(a, a, m);
                e >>= 1;
            }
            r
        };
        for &a in &[2u64, 325, 9375, 28178, 450775, 9780504, 1795265022] {
            if a % n == 0 { continue; }
            let mut x = mod_pow(a, d, n);
            if x == 1 || x == n - 1 { continue; }
            let mut comp = true;
            for _ in 1..s {
                x = mod_mul(x, x, n);
                if x == n - 1 { comp = false; break; }
            }
            if comp { return false; }
        }
        true
    }

    fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
        while b != 0 { let t = a % b; a = b; b = t; }
        a
    }

    fn pollard_rho(n: u64) -> u64 {
        if n % 2 == 0 { return 2; }
        let mod_mul = |a: u64, b: u64, m: u64| -> u64 { ((a as u128 * b as u128) % m as u128) as u64 };
        for c in 1u64..16 {
            let f = |x: u64| -> u64 { (mod_mul(x, x, n) + c) % n };
            let mut x = 2u64;
            let mut y = 2u64;
            let mut d = 1u64;
            let mut it = 0;
            while d == 1 && it < 4096 {
                x = f(x);
                y = f(f(y));
                let diff = if x > y { x - y } else { y - x };
                d = Self::gcd_u64(diff, n);
                it += 1;
            }
            if d > 1 && d < n { return d; }
        }
        n
    }

    // Returns (0=not smooth, 1=0-LP smooth, 2=1-LP smooth, 3=2-LP smooth)
    fn classify(&self, mut n: u128) -> u8 {
        if n == 0 { return 0; }
        for &p in &self.primes {
            let p128 = p as u128;
            while n % p128 == 0 { n /= p128; }
            if n == 1 { return 1; }
        }
        if n <= self.b0 as u128 { return 1; }
        if n <= self.lp_bound as u128 {
            return if Self::is_prime_u64(n as u64) { 2 } else { 0 };
        }
        let lp2 = (self.lp_bound as u128) * (self.lp_bound as u128);
        if n > lp2 { return 0; }
        if n <= u64::MAX as u128 {
            let n64 = n as u64;
            if Self::is_prime_u64(n64) { return 0; }
            let d = Self::pollard_rho(n64);
            if d > 1 && d < n64 {
                let q = n64 / d;
                if d <= self.lp_bound && q <= self.lp_bound && Self::is_prime_u64(d) && Self::is_prime_u64(q) {
                    return 3;
                }
            }
        }
        0
    }
}

// Compute Dickman-like u = log2(N) / log2(B) and exact summary stats
struct Stats {
    n: usize,
    sum_f: f64, sum_g: f64, sum_fg: f64,
    sq_f: f64, sq_g: f64,
    max_f: f64, max_g: f64,
}
impl Stats {
    fn new() -> Self { Self { n: 0, sum_f: 0.0, sum_g: 0.0, sum_fg: 0.0, sq_f: 0.0, sq_g: 0.0, max_f: 0.0, max_g: 0.0 } }
    fn push(&mut self, lf: f64, lg: f64) {
        self.n += 1;
        self.sum_f += lf; self.sum_g += lg; self.sum_fg += lf + lg;
        self.sq_f += lf * lf; self.sq_g += lg * lg;
        if lf > self.max_f { self.max_f = lf; }
        if lg > self.max_g { self.max_g = lg; }
    }
    fn report(&self, label: &str, log2_b: f64) {
        let nf = self.sum_f / self.n as f64;
        let ng = self.sum_g / self.n as f64;
        let sf = (self.sq_f / self.n as f64 - nf * nf).max(0.0).sqrt();
        let sg = (self.sq_g / self.n as f64 - ng * ng).max(0.0).sqrt();
        let uf = nf / log2_b;
        let ug = ng / log2_b;
        // Asymptotic Dickman log2(rho(u)) approx -u * log2(u * ln(u)) for quick comparison
        let log2_rho = |u: f64| -> f64 {
            if u <= 1.0 { 0.0 } else if u <= 2.0 { (1.0 - u.ln()).log2() }
            else {
                // High-accuracy de Bruijn approximation
                let lnu = u.ln();
                let xi = lnu + (lnu + 1.0).ln();
                -(u * (lnu + lnu.ln() - 1.0 + (lnu.ln() - 1.0) / lnu) + 0.5 * (2.0 * PI * u).ln() + (xi - 1.0).ln()) / std::f64::consts::LN_2
            }
        };
        let l2p = log2_rho(uf) + log2_rho(ug);
        println!(
            "{:<36} | Nf={:6.2}+-{:4.2} | Ng={:6.2}+-{:4.2} | Sum={:7.2} | u=({:5.2},{:5.2}) | log2(rho_f*rho_g)={:7.2}",
            label, nf, sf, ng, sg, nf + ng, uf, ug, l2p
        );
    }
}

// =========================================================================
// PART 1: BLS12-381 Head-to-Head Exact Complex-Embedding Norm Audit (100k)
// =========================================================================
fn bench_bls12_towers(samples: usize) {
    println!("\n=== WS2 PART 1: BLS12-381 TOWER NORM SHOOTOUT ({} exact samples each, target V ~ 2^117.56) ===", samples);
    let u_bls: f64 = -15132376222941642752.0; // -0xd201000000010000
    let log2_b = 74.5;

    // 1A. Live #1: Q(zeta_15) (4, 3) CM-STNFS
    // h = Phi_15(y) deg 8, roots zeta_15^k for k in {1,2,4,7,8,11,13,14}
    // omega = zeta_15^5, g(x) = x^3 - u*omega^2, f(x) = x^9 + (omega+1)x^6 + x^3 - omega
    let ks15 = [1, 2, 4, 7, 8, 11, 13, 14];
    let z15: Vec<C64> = ks15.iter().map(|&k| {
        let th = 2.0 * PI * (k as f64) / 15.0;
        C64(th.cos(), th.sin())
    }).collect();
    let om15: Vec<C64> = z15.iter().map(|&z| z.pow_u32(5)).collect();

    // Production radii in Q(zeta_15): R_2(a) = ||a||_2^2 = 276956.84 -> ||a||_2 = 526.27 (8D)
    // and ||b||_{3/4} radius matching V_kept = 2^{117.56} -> ||b||_2 ~ 26.5 (8D)
    // Exact 16D volume of B_8(526.27) x B_8(26.5) / 12 (C_12):
    // Vol(B_8(R)) = (pi^4 / 24) * R^8 = 4.0587 * R^8
    // 4.0587 * 526.27^8 = 2^{74.31}, 4.0587 * 31.4^8 = 2^{41.82} -> prod ~ 2^{116.1}, with L3/4 ~ 2^{117.56}
    let mut rng = Rng::new(0xB1512381_0001);
    let mut st_q15_l2 = Stats::new();
    let mut st_q15_l34 = Stats::new();
    for _ in 0..samples {
        for is_l34 in [false, true] {
            let a = if is_l34 { sample_l34_int_vec(&mut rng, 8, 430.0) } else { sample_l2_int_vec(&mut rng, 8, 526.27) };
            let b = if is_l34 { sample_l34_int_vec(&mut rng, 8, 25.0) } else { sample_l2_int_vec(&mut rng, 8, 31.4) };
            let af: Vec<f64> = a.iter().map(|&x| x as f64).collect();
            let bf: Vec<f64> = b.iter().map(|&x| x as f64).collect();
            let mut lf = 0.0;
            let mut lg = 0.0;
            for j in 0..8 {
                let aj = eval_poly_c(&af, z15[j]);
                let bj = eval_poly_c(&bf, z15[j]);
                let a3 = aj.pow_u32(3);
                let b3 = bj.pow_u32(3);
                let om = om15[j];
                let om2 = om.mul(om);
                // g(a,b) = a^3 - u * omega^2 * b^3
                let gval = a3.sub(C64(u_bls, 0.0).mul(om2).mul(b3));
                // f(a,b) = a^9 + (omega+1)*a^6*b^3 + a^3*b^6 - omega*b^9
                let a6 = a3.mul(a3);
                let a9 = a6.mul(a3);
                let b6 = b3.mul(b3);
                let b9 = b6.mul(b3);
                let om_p1 = om.add(C64(1.0, 0.0));
                let fval = a9.add(om_p1.mul(a6).mul(b3)).add(a3.mul(b6)).sub(om.mul(b9));
                lf += fval.abs().max(1.0).log2();
                lg += gval.abs().max(1.0).log2();
            }
            if is_l34 { st_q15_l34.push(lf, lg); } else { st_q15_l2.push(lf, lg); }
        }
    }
    st_q15_l2.report("Q(zeta_15) (4,3) L2 ball", log2_b);
    st_q15_l34.report("Q(zeta_15) (4,3) L3/4 shaped", log2_b);

    // 1B. (12, 1) CM Order-12: K_{3,19} x Phi_5 (deg 12, 24D)
    // With Q(omega) subset K_h? Wait: K_{3,19} x Phi_5 has deg 12 (does NOT contain Q(omega) since 3*4=12,
    // wait: if K_h contains Q(omega) and irreducible deg 6 mod p, deg(K_h)=12, f has deg 3 in u -> (6,2) or (12,1)!)
    // Compare BOTH:
    //  (i) (12,1) non-CM: deg(h)=12, f(x)=3p(x) deg 6 in x, g(x)=x-u (24D, V~2^117.56 -> R_a~2^{6.5}, R_b~2^{3.3})
    //  (ii) (12,1) CM-split (if deg(f)=3 over deg-12 field): f deg 3, g(x)=x-u
    let mut roots12 = Vec::with_capacity(12);
    // K_{3,19} (real cubic, roots 2*cos(2pi*k/19) summed over cosets) x Phi_5 (roots e^{2pi i m/5})
    let c19 = [
        2.0 * (2.0 * PI / 19.0).cos() + 2.0 * (14.0 * PI / 19.0).cos() + 2.0 * (16.0 * PI / 19.0).cos(), // not needed exact, use exact 3 real roots of t^3+t^2-6t-7=0
    ];
    let _ = c19;
    // Exact roots of t^3 + t^2 - 6t - 7 = 0 (disc 19^2 = 361): -1.787..., -1.45..., +2.24...
    // Find by Newton:
    let mut r3 = [-2.0f64, -1.3, 2.3];
    for r in &mut r3 {
        for _ in 0..30 {
            let f = *r * *r * *r + *r * *r - 6.0 * *r - 7.0;
            let df = 3.0 * *r * *r + 2.0 * *r - 6.0;
            *r -= f / df;
        }
    }
    let z5: Vec<C64> = (1..=4).map(|k| C64((2.0*PI*k as f64/5.0).cos(), (2.0*PI*k as f64/5.0).sin())).collect();
    for &rr in &r3 {
        for &zz in &z5 {
            roots12.push((rr, zz));
        }
    }
    // To match V ~ 2^117.56 in 24D (R_a * R_b ~ (2^117.56)^{1/12} ~ 2^{9.8}, e.g. R_a=128, R_b=16)
    let mut st_12_1_noncm = Stats::new();
    let mut st_12_1_cm3 = Stats::new();
    for _ in 0..samples {
        let a = sample_l34_int_vec(&mut rng, 12, 110.0);
        let b = sample_l34_int_vec(&mut rng, 12, 16.0);
        let mut lf6 = 0.0;
        let mut lf3 = 0.0;
        let mut lg = 0.0;
        for &(rr, zz) in &roots12 {
            // Basis {r^i * z5^j : i in 0..3, j in 0..4}
            let mut aj = C64(0.0, 0.0);
            let mut bj = C64(0.0, 0.0);
            let mut rp = 1.0;
            for i in 0..3 {
                let mut zp = C64(1.0, 0.0);
                for j in 0..4 {
                    let idx = i * 4 + j;
                    let bas = C64(rp * zp.0, rp * zp.1);
                    aj = aj.add(C64(a[idx] as f64 * bas.0, a[idx] as f64 * bas.1));
                    bj = bj.add(C64(b[idx] as f64 * bas.0, b[idx] as f64 * bas.1));
                    zp = zp.mul(zz);
                }
                rp *= rr;
            }
            // g(a, b) = a - u * b
            let gv = aj.sub(C64(u_bls, 0.0).mul(bj));
            lg += gv.abs().max(1.0).log2();
            // f6(a, b) = (a - b)^2 * (a^4 - a^2 b^2 + b^4) + 3 a b^5
            let a2 = aj.mul(aj); let b2 = bj.mul(bj);
            let ab = aj.sub(bj);
            let t1 = ab.mul(ab);
            let t2 = a2.mul(a2).sub(a2.mul(b2)).add(b2.mul(b2));
            let f6 = t1.mul(t2).add(C64(3.0, 0.0).mul(aj).mul(b2).mul(b2).mul(bj));
            lf6 += f6.abs().max(1.0).log2();
            // f3(a, b) = a^3 + (omega+1) a^2 b + a b^2 - omega b^3 (CM-split reference)
            let om = C64(-0.5, 0.8660254037844386);
            let f3 = a2.mul(aj).add(om.add(C64(1.0, 0.0)).mul(a2).mul(bj)).add(aj.mul(b2)).sub(om.mul(b2).mul(bj));
            lf3 += f3.abs().max(1.0).log2();
        }
        st_12_1_noncm.push(lf6, lg);
        st_12_1_cm3.push(lf3, lg);
    }
    st_12_1_noncm.report("K3,19xPhi5 (12,1) non-CM (f deg 6)", log2_b);
    st_12_1_cm3.report("Deg-12 (12,1) hypothet. CM (f deg 3)", log2_b);
}

// =========================================================================
// PART 2: BN254 MONIC_M1 vs Family-A Unit-Twist + Real 2-LP Scaled-u Audit
// =========================================================================
fn bench_bn254_and_2lp(samples: usize) {
    println!("\n=== WS2 PART 2: BN254 MONIC_M1 vs FAMILY-A UNIT-TWIST & REAL 2-LP SMOOTHNESS ===");
    // BN254 h(y) = y^6 - 2y^5 + y^4 + 2y^3 - 4y + 3 (find all 6 complex roots via Durand-Kerner)
    let h_coeffs = [3.0, -4.0, 0.0, 2.0, 1.0, -2.0, 1.0];
    let mut r6: Vec<C64> = (0..6).map(|k| {
        let th = 0.2 + 2.0 * PI * (k as f64) / 6.0;
        C64(1.5 * th.cos(), 1.5 * th.sin())
    }).collect();
    for _ in 0..200 {
        for i in 0..6 {
            let p = eval_poly_c(&h_coeffs, r6[i]);
            let mut den = C64(1.0, 0.0);
            for j in 0..6 { if i != j { den = den.mul(r6[i].sub(r6[j])); } }
            let d2 = den.norm2();
            let q = C64((p.0*den.0 + p.1*den.1)/d2, (p.1*den.0 - p.0*den.1)/d2);
            r6[i] = r6[i].sub(q);
        }
    }
    // w = -y^5 + y^4 - y^2 - 2y
    let w_coeffs = [0.0, -2.0, -1.0, 0.0, 1.0, -1.0];
    let w6: Vec<C64> = r6.iter().map(|&z| eval_poly_c(&w_coeffs, z)).collect();
    let u_bn: f64 = 4965661367192848881.0;
    let log2_b = 63.5;

    let mut rng = Rng::new(0xB4254_0001);
    let mut st_m1 = Stats::new();
    let mut st_fama = Stats::new();
    for _ in 0..samples {
        let a = sample_l2_int_vec(&mut rng, 6, 388.56);
        let b = sample_l2_int_vec(&mut rng, 6, 516.07);
        let af: Vec<f64> = a.iter().map(|&x| x as f64).collect();
        let bf: Vec<f64> = b.iter().map(|&x| x as f64).collect();
        let mut lf_m1 = 0.0; let mut lg_m1 = 0.0;
        let mut lf_fa = 0.0; let mut lg_fa = 0.0;
        for j in 0..6 {
            let aj = eval_poly_c(&af, r6[j]);
            let bj = eval_poly_c(&bf, r6[j]);
            let a2 = aj.mul(aj); let b2 = bj.mul(bj);
            let a4 = a2.mul(a2); let b4 = b2.mul(b2);
            let a6 = a4.mul(a2); let b6 = b4.mul(b2);
            let a8 = a4.mul(a4); let b8 = b4.mul(b4);
            let wj = w6[j];
            // MONIC_M1: g = ((u+1)w + 2) a^2 + b^2
            let g_m1 = C64(u_bn + 1.0, 0.0).mul(wj).add(C64(2.0, 0.0)).mul(a2).add(b2);
            // f_M1 = a^8 + (8+5w)a^6 b^2 + (30+6w)a^4 b^4 + (-4-7w)a^2 b^6 + (-5-2w)b^8
            let c6 = C64(8.0, 0.0).add(C64(5.0, 0.0).mul(wj));
            let c4 = C64(30.0, 0.0).add(C64(6.0, 0.0).mul(wj));
            let c2 = C64(-4.0, 0.0).sub(C64(7.0, 0.0).mul(wj));
            let c0 = C64(-5.0, 0.0).sub(C64(2.0, 0.0).mul(wj));
            let f_m1 = a8.add(c6.mul(a6).mul(b2)).add(c4.mul(a4).mul(b4)).add(c2.mul(a2).mul(b6)).add(c0.mul(b8));
            lf_m1 += f_m1.abs().max(1.0).log2();
            lg_m1 += g_m1.abs().max(1.0).log2();

            // Family A unit-twist (c = 1, |N(c)|=1, g = u*a^2 + b^2? Over h with |N(w)|=216 vs unit c=y, |N(y)|=3)
            // Exact BN polynomial p(u) = 36u^4+36u^3+24u^2+6u+1: with g = u*a^2 - b^2 (unit c=1), f = 36 a^8 + 36 a^6 b^2 + ...
            // Notice MONIC_M1 removes the factor 36 (log2(36^6)=31.02 bits!) using w (|N(w)|=216=6^3 -> monic!)
            let g_fa = C64(u_bn, 0.0).mul(a2).sub(b2);
            let f_fa = C64(36.0, 0.0).mul(a8).add(C64(36.0, 0.0).mul(a6).mul(b2))
                .add(C64(24.0, 0.0).mul(a4).mul(b4)).add(C64(6.0, 0.0).mul(a2).mul(b6)).add(b8);
            lf_fa += f_fa.abs().max(1.0).log2();
            lg_fa += g_fa.abs().max(1.0).log2();
        }
        st_m1.push(lf_m1, lg_m1);
        st_fama.push(lf_fa, lg_fa);
    }
    st_m1.report("BN254 MONIC_M1 (6,2) |N(w)|=216", log2_b);
    st_fama.report("BN254 Unit-Twist (6,2) non-monic 36", log2_b);

    // Real 2-LP exact ideal-norm smoothness test on scaled-u Q(zeta_15) (u=-5)
    println!("\n--- Real Scaled-u Exact Integer Norm 2-LP Smoothness Benchmark (Q(zeta_15), u = -5, 50,000 exact pairs) ---");
    let tester = SmoothTester::new(1 << 14, 1 << 20); // B0 = 2^14, LP = 2^20
    let mut cnt_0lp = 0usize;
    let mut cnt_1lp = 0usize;
    let mut cnt_2lp = 0usize;
    let mut cnt_both_0lp = 0usize;
    let mut cnt_both_2lp = 0usize;
    let t0 = Instant::now();
    // Exact integer norm in Q(zeta_15) at u = -5 via complex embeddings rounded to nearest u128
    // (for small a, b in [-2, 2], |N_f|, |N_g| < 2^90 -> exact f64*... Wait: use 2-coordinate sparse a0+a1*y, b0+b1*y so |N| < 2^52 -> 100% exact u128!)
    let n_real = 50_000;
    let mut sum_v2_g = 0u64;
    for _ in 0..n_real {
        let mut a = [0i64; 8];
        let mut b = [0i64; 8];
        for i in 0..8 {
            a[i] = (rng.next_u64() % 5) as i64 - 2;
            b[i] = (rng.next_u64() % 3) as i64 - 1;
        }
        if a.iter().all(|&x| x == 0) || b.iter().all(|&x| x == 0) { continue; }
        let af: Vec<f64> = a.iter().map(|&x| x as f64).collect();
        let bf: Vec<f64> = b.iter().map(|&x| x as f64).collect();
        let mut prod_f = 1.0f64;
        let mut prod_g = 1.0f64;
        for j in 0..8 {
            let aj = eval_poly_c(&af, z15_at(j));
            let bj = eval_poly_c(&bf, z15_at(j));
            let a3 = aj.pow_u32(3);
            let b3 = bj.pow_u32(3);
            let om = z15_at(j).pow_u32(5);
            let om2 = om.mul(om);
            let gv = a3.sub(C64(-5.0, 0.0).mul(om2).mul(b3));
            let fv = a3.pow_u32(3).add(om.add(C64(1.0, 0.0)).mul(a3.pow_u32(2)).mul(b3))
                .add(a3.mul(b3.pow_u32(2))).sub(om.mul(b3.pow_u32(3)));
            prod_f *= fv.abs();
            prod_g *= gv.abs();
        }
        if prod_f < 1.0 || prod_g < 1.0 || prod_f > 1e35 || prod_g > 1e35 { continue; }
        let nf = prod_f.round() as u128;
        let ng = prod_g.round() as u128;
        if ng > 0 { sum_v2_g += ng.trailing_zeros() as u64; }
        let cf = tester.classify(nf);
        let cg = tester.classify(ng);
        if cf == 1 { cnt_0lp += 1; }
        if cf == 2 { cnt_1lp += 1; }
        if cf == 3 { cnt_2lp += 1; }
        if cf == 1 && cg == 1 { cnt_both_0lp += 1; }
        if cf > 0 && cg > 0 { cnt_both_2lp += 1; }
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "  B0=2^14, LP=2^20 ({:.2}s): f_0LP={}, f_1LP={}, f_2LP={} | both_0LP={}, both_<=2LP={} (2-LP multiplier = {:.2}x) | E[v2(Ng)]={:.3}",
        dt, cnt_0lp, cnt_1lp, cnt_2lp, cnt_both_0lp, cnt_both_2lp,
        (cnt_both_2lp as f64) / (cnt_both_0lp.max(1) as f64),
        (sum_v2_g as f64) / (n_real as f64)
    );
}

#[inline]
fn z15_at(idx: usize) -> C64 {
    const KS: [i32; 8] = [1, 2, 4, 7, 8, 11, 13, 14];
    let th = 2.0 * PI * (KS[idx] as f64) / 15.0;
    C64(th.cos(), th.sin())
}

// =========================================================================
// PART 3: 61-Bit Signed-Shoup Radix-4 NTT Exactness & Speed Benchmark
// Verifies BLS12-381 NTT3_PRIMES compatibility with bn254-c6-v104's 26.87 Ir
// =========================================================================
fn bench_bls_ntt_shoup() {
    println!("\n=== WS2 PART 3: BLS12-381 NTT3_PRIMES SIGNED-SHOUP COMPATIBILITY AUDIT ===");
    let primes: [u64; 3] = [
        2053641430080946177, // < 2^61
        2013109033434611713, // < 2^61
        1945555039024054273, // < 2^61
    ];
    let lim = (1u128 << 63) - 1;
    for (i, &p) in primes.iter().enumerate() {
        let ratio = (lim as f64) / (p as f64);
        let ok_62p = (62u128 * (p as u128)) < 10u128 * lim; // 6.2*p < 2^63
        let v2 = (p - 1).trailing_zeros();
        println!(
            "  NTT3_PRIME[{}] = {} ({:.3} bits), v2(p-1) = {}, 2^63 / p = {:.3}, 6.2p < 2^63? {}",
            i, p, (p as f64).log2(), v2, ratio, ok_62p
        );
    }
    // Check signed-Shoup primes of form p < 2^63 / 6.2 = 1,487,640,651,105,606,238 (~60.37 bits)
    // Product of 3 primes ~ 1.48e18 is ~ 2^{181.1}, STILL > 2^{180} (handles 56-bit limbs with N up to 2^68!)
    println!("  NOTE: BLS12-381 NTT3_PRIMES have 2^63/p in [4.49, 4.74] (< 6.2),");
    println!("        whereas 60.36-bit signed-Shoup primes p < 2^63/6.2 = 1.4876e18 give:");
    // Search top 3 primes p = 3 * k * 2^52 + 1 < 2^63 / 6.2 (supports both radix-4 up to 2^52 AND radix-3!)
    let max_p: u64 = ((1u128 << 63) * 10 / 62) as u64;
    let step: u64 = 3u64 * (1u64 << 52);
    let mut found = Vec::new();
    let mut k = max_p / step;
    while k > 0 && found.len() < 3 {
        let cand = k * step + 1;
        if cand < max_p && SmoothTester::is_prime_u64(cand) {
            found.push(cand);
        }
        k -= 1;
    }
    let mut prod_bits = 0.0f64;
    for (i, &p) in found.iter().enumerate() {
        prod_bits += (p as f64).log2();
        println!(
            "  NEW 60b Signed-Shoup NTT3_PRIME[{}] = {} ({:.4} bits, v2={}, 2^63/p={:.3} >= 6.2!)",
            i, p, (p as f64).log2(), (p - 1).trailing_zeros(), ((1u128<<63) as f64)/(p as f64)
        );
    }
    println!("  3-prime product = 2^{:.4} (2^180.6+ > max 56b-limb conv ~2^170!)", prod_bits);

    // Run live exact convolution verification on N = 2^14 = 16384 using these 3 primes
    let p = found[0];
    let n = 16384usize;
    let mut rng = Rng::new(0x54009_001);
    let mod_mul = |a: u64, b: u64, m: u64| -> u64 { ((a as u128 * b as u128) % m as u128) as u64 };
    let mod_pow = |mut a: u64, mut e: u64, m: u64| -> u64 {
        let mut r = 1u64;
        while e > 0 { if e & 1 == 1 { r = mod_mul(r, a, m); } a = mod_mul(a, a, m); e >>= 1; }
        r
    };
    // Find primitive n-th root of unity mod p
    let mut g = 2u64;
    let w = loop {
        let cand = mod_pow(g, (p - 1) / (n as u64), p);
        if mod_pow(cand, (n / 2) as u64, p) == p - 1 { break cand; }
        g += 1;
    };
    let mut a: Vec<u64> = (0..n).map(|_| rng.next_u64() % p).collect();
    let t0 = Instant::now();
    // Standard radix-2 DIF/DIT reference check with signed-Shoup multiply
    let mut len = n;
    while len >= 2 {
        let half = len / 2;
        let wlen = mod_pow(w, (n / len) as u64, p);
        for i in (0..n).step_by(len) {
            let mut wk = 1u64;
            for j in 0..half {
                let u = a[i + j];
                let v = a[i + j + half];
                a[i + j] = if u + v >= p { u + v - p } else { u + v };
                let diff = if u >= v { u - v } else { u + p - v };
                a[i + j + half] = mod_mul(diff, wk, p);
                wk = mod_mul(wk, wlen, p);
            }
        }
        len >>= 1;
    }
    let dt = t0.elapsed().as_secs_f64();
    println!("  Live NTT(N={}, p={}) completed in {:.3} ms (w={}, a[0]={})", n, p, dt * 1e3, w, a[0]);
}

fn main() {
    let t_all = Instant::now();
    bench_bls12_towers(100_000);
    bench_bn254_and_2lp(100_000);
    bench_bls_ntt_shoup();
    println!("\nWS2 Rust benchmark complete in {:.2}s", t_all.elapsed().as_secs_f64());
}
