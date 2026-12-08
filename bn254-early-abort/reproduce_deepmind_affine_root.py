#!/usr/bin/env python3
"""
Exact reproduction of Google DeepMind's working paper:
  "Modular Roots from a Restricted Oracle: Faster Affine Roots and a 1024-bit Computation"
  (Dvijotham, Heninger, Thome, Kohli et al., Nov 2026)

Reproduces:
  1. Figure 4 & Theorem 4.1 / Corollary 4.2 / Proposition 4.3 AT FULL 1024-BIT SCALE:
     Lagrange-Gauss 2D ratio lattice reduction + exact rounding + 3x3 neighbor search
     for one-sided windows W = 2^508 .. 2^515, plus end-to-end 1024-bit RSA affine-oracle
     root simulation checking x^e == r (mod N).
  2. Theorem 3.1 & Multi-Stage Early Abort Theorem (Section 1.1 & Section 3):
     Exact optimal s-stage left Riemann sum C_s of r^2 on [0,1], exact exponent convergence
     to (4y/3)^(1/3) (1.1006 for y=1, 1.3867 for y=2), and exact AMR tradeoff constants
     c_AMR = 1.5803, offline 1.5930 -> online 1.5263, offline 1.6373 -> online 1.3867.
"""

import math
import random
import time


# ==============================================================================
# PART 1: 1024-BIT AFFINE ORACLE THRESHOLD (THEOREM 4.1 / FIGURE 4)
# ==============================================================================

def lagrange_gauss_2d(v1, v2):
    """Exact integer Lagrange-Gauss reduction of a 2D lattice basis."""
    a1, a2 = v1
    b1, b2 = v2
    na = a1 * a1 + a2 * a2
    nb = b1 * b1 + b2 * b2
    if nb < na:
        a1, a2, b1, b2 = b1, b2, a1, a2
        na, nb = nb, na
    while True:
        dot = a1 * b1 + a2 * b2
        # Nearest integer mu = round(dot / na) using exact integer arithmetic
        if dot >= 0:
            mu = (2 * dot + na) // (2 * na)
        else:
            mu = -((2 * (-dot) + na) // (2 * na))
        b1 -= mu * a1
        b2 -= mu * a2
        nb = b1 * b1 + b2 * b2
        if nb >= na:
            return (a1, a2), (b1, b2)
        a1, a2, b1, b2 = b1, b2, a1, a2
        na, nb = nb, na


def div_round_nearest(num, den):
    """Exact round(num / den) for integers (den > 0)."""
    if den < 0:
        num, den = -num, -den
    if num >= 0:
        return (2 * num + den) // (2 * den)
    return -((2 * (-num) + den) // (2 * den))


def find_affine_ratio(N, c, rho, W):
    """
    Find z, z' in [0, W) such that (c + z) == rho * (c + z') (mod N),
    i.e., z - rho * z' == rho * c - c (mod N).

    Wait: Lattice Lambda_rho = {(x, y) in Z^2 : x == rho * y (mod N)}, det = N.
    Notice (z, z') lies in the coset (t0, 0) + Lambda_rho where t0 = (rho*c - c) mod N.
    We want a point (z, z') = (t0, 0) - (x, y) with (x, y) in Lambda_rho,
    closest to target center (W/2, W/2), i.e. (x, y) in Lambda_rho closest to
    (tx, ty) = (t0 - W/2, -W/2).
    Use Lagrange-Gauss + exact linear-algebra rounding + 3x3 neighbor search!
    """
    t0 = (rho * c - c) % N
    # Basis of Lambda_rho: (N, 0) and (rho, 1)
    u, v = lagrange_gauss_2d((N, 0), (rho, 1))
    u1, u2 = u
    v1, v2 = v
    det = u1 * v2 - u2 * v1  # |det| == N

    # Target in double-scaled integer coordinates to handle W/2 exactly:
    # 2*(tx, ty) = (2*t0 - W, -W)
    tx2 = 2 * t0 - W
    ty2 = -W

    # Solve alpha*u + beta*v = (tx, ty) => 2*det*alpha = tx2*v2 - ty2*v1
    det2 = 2 * det
    a0 = div_round_nearest(tx2 * v2 - ty2 * v1, det2)
    b0 = div_round_nearest(u1 * ty2 - u2 * tx2, det2)

    # Search 3x3 lattice neighbors around (a0, b0)
    for da in (-1, 0, 1):
        aa = a0 + da
        for db in (-1, 0, 1):
            bb = b0 + db
            x = aa * u1 + bb * v1
            y = aa * u2 + bb * v2
            z = t0 - x
            zp = -y
            if 0 <= z < W and 0 <= zp < W:
                # Verify exact congruence
                if (c + z - rho * (c + zp)) % N == 0:
                    return z, zp
    return None


def reproduce_figure4(trials_per_w=1000, seed=20261205):
    """Reproduce DeepMind Figure 4 at full 1024-bit scale."""
    rng = random.Random(seed)
    print("=== PART 1A: 1024-Bit Figure 4 Reproduction (Theorem 4.1 / Prop 4.3) ===")
    print(f"Running {trials_per_w} random 1024-bit odd moduli per window size W = 2^508 .. 2^515...\n")
    paper_ref = {
        508: "0.53%",
        511: "31.7%",
        512: "79.6% (1.26 draws)",
    }
    print(f"{'log2(W)':>7} | {'Measured':>9} | {'Avg Draws':>9} | {'W^2/N':>9} | {'2W^2/N UB':>9} | {'Paper Ref':>18}")
    print("-" * 76)
    t_start = time.time()
    for k in range(508, 516):
        W = 1 << k
        hits = 0
        sum_ratio = 0.0
        for _ in range(trials_per_w):
            # Fresh random odd N uniform in [2^1023, 2^1024), fresh c, fresh rho
            N = (1 << 1023) | rng.getrandbits(1023) | 1
            c = rng.randrange(1, N)
            rho = rng.randrange(1, N)
            sum_ratio += (W * W) / N
            if find_affine_ratio(N, c, rho, W) is not None:
                hits += 1
        rate = hits / trials_per_w
        avg_w2n = sum_ratio / trials_per_w
        draws_str = f"{1.0/rate:.2f}" if rate > 0 else "inf"
        ref = paper_ref.get(k, "")
        print(f"  2^{k:<3d} | {100*rate:8.2f}% | {draws_str:>9} | {100*avg_w2n:8.2f}% | {100*min(1.0,2*avg_w2n):8.2f}% | {ref:>18}")
    print(f"\nCompleted {8 * trials_per_w} full 1024-bit Lagrange-Gauss + Babai draws in {time.time() - t_start:.2f}s.\n")


def is_probable_prime(n, k=20):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    r, d = 0, n - 1
    while d % 2 == 0:
        r += 1
        d //= 2
    rng = random.Random(n & 0xFFFFFFFF)
    for _ in range(k):
        a = rng.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def gen_prime(bits, rng):
    while True:
        cand = (1 << (bits - 1)) | rng.getrandbits(bits - 1) | 1
        if is_probable_prime(cand):
            return cand


def reproduce_1024bit_rsa_affine_simulation(seed=42):
    """
    End-to-end 1024-bit RSA test of Theorem 4.1:
    Given ONLY a restricted affine oracle O_{c, W}(z) = (c + z)^d mod N for 0 <= z < 2^512
    (modelling a 64-byte SHA-512 PKCS#1 v1.5 signing interface at 1024 bits),
    compute exact e-th roots of 10 uniformly random unrestricted 1024-bit residues r mod N!
    """
    print("=== PART 1B: End-to-End 1024-Bit RSA Affine-to-Unrestricted Oracle Simulation ===")
    rng = random.Random(seed)
    e = 65537
    p = gen_prime(512, rng)
    q = gen_prime(512, rng)
    N = p * q
    phi = (p - 1) * (q - 1)
    d = pow(e, -1, phi)

    # Simulate PKCS#1 v1.5 prefix c (fixed high 512 bits) + 64-byte variable suffix z in [0, 2^512)
    W = 1 << 512
    c = (0x0001FFFFFFFFFFFFFFFFFFFFFFFF << 512) % N  # fixed prefix block

    oracle_calls = 0
    def affine_oracle(z):
        nonlocal oracle_calls
        assert 0 <= z < W, "Affine oracle rejected out-of-window input!"
        oracle_calls += 1
        return pow((c + z) % N, d, N)

    total_draws = 0
    num_targets = 20
    for idx in range(num_targets):
        r = rng.randrange(2, N)
        while math.gcd(r, N) != 1:
            r = rng.randrange(2, N)
        # Re-randomize rho = r * s^e mod N until 2D lattice reduction lands inside [0, 2^512)^2
        draws = 0
        while True:
            draws += 1
            s = rng.randrange(2, N)
            if math.gcd(s, N) != 1:
                continue
            rho = (r * pow(s, e, N)) % N
            sol = find_affine_ratio(N, c, rho, W)
            if sol is not None:
                z, zp = sol
                # Make ONLY 2 admissible queries to affine_oracle!
                root_num = affine_oracle(z)
                root_den = affine_oracle(zp)
                # Recover r^(1/e) = (c+z)^(1/e) * (c+z')^(-1/e) * s^(-1) mod N
                r_root = (root_num * pow(root_den, -1, N) * pow(s, -1, N)) % N
                assert pow(r_root, e, N) == r, "Root verification FAILED!"
                break
        total_draws += draws

    print(f"Modulus bit length: {N.bit_length()} bits (e = {e})")
    print(f"Affine window: W = 2^512 (64-byte SHA-512 variable field; N^(1/2) threshold)")
    print(f"Verified exact e-th roots for {num_targets}/{num_targets} random 1024-bit residues!")
    print(f"Total affine oracle calls: {oracle_calls} ({oracle_calls/num_targets:.1f} queries/target; exact 2.0)")
    print(f"Average re-randomization draws per target: {total_draws/num_targets:.2f} (paper Fig. 4: 1.26)\n")


# ==============================================================================
# PART 2: THEOREM 3.1 (AMR EXPONENTS & OPTIMAL MULTI-STAGE EARLY ABORT)
# ==============================================================================

def optimal_left_riemann_sum(s):
    """
    Maximize C_s = sum_{j=0}^{s-1} r_j^2 * (r_{j+1} - r_j)
    over 0 = r_0 < r_1 < ... < r_s = 1.
    First-order optimality for r_j (1 <= j <= s-1):
      dC_s / dr_j = r_{j-1}^2 + 2*r_j*(r_{j+1} - r_j) - r_j^2 = 0
      => 2*r_j*r_{j+1} = 3*r_j^2 - r_{j-1}^2
      => r_{j+1} = (3/2)*r_j - (1/2)*(r_{j-1}^2 / r_j)
    Notice this is scale-invariant! Start with u_0 = 0, u_1 = 1, recur u_{j+1} = 1.5*u_j - 0.5*u_{j-1}^2/u_j,
    then normalize r_j = u_j / u_s!
    """
    u = [0.0, 1.0]
    for j in range(1, s):
        u_next = 1.5 * u[j] - 0.5 * (u[j - 1] ** 2) / u[j]
        u.append(u_next)
    r = [x / u[s] for x in u]
    C_s = sum((r[j] ** 2) * (r[j + 1] - r[j]) for j in range(s))
    return C_s, r


def reproduce_theorem31():
    print("=== PART 2: Theorem 3.1 (Early Abort Riemann Sums & AMR Tradeoff Frontier) ===")
    print("A. Optimal s-stage Early-Abort Exponents L_N[1/3, (3*(1-C_s)^2*y)^(1/3)]:")
    print(f"{'Stages s':>8} | {'C_s':>10} | {'y=1 (NFS init)':>14} | {'y=2 (AMR init)':>14} | {'Note'}")
    print("-" * 76)
    for s in [1, 2, 3, 4, 5, 10, 50, 500]:
        C_s, _ = optimal_left_riemann_sum(s)
        e_y1 = (3.0 * ((1.0 - C_s) ** 2) * 1.0) ** (1.0 / 3.0)
        e_y2 = (3.0 * ((1.0 - C_s) ** 2) * 2.0) ** (1.0 / 3.0)
        note = ""
        if s == 1: note = "JNT07: 3^(1/3)=1.4422, 6^(1/3)=1.8171"
        elif s == 2: note = "Matches Barbulescu [Bar13] 2-stage"
        elif s == 3: note = "Beats [Bar13]; AMR init < 1.5803!"
        elif s == 4: note = "AMR init < c_SNFS = 1.5263!"
        elif s == 500: note = "Limit: (4/3)^(1/3)=1.1006, (8/3)^(1/3)=1.3867"
        print(f"{s:>8d} | {C_s:10.6f} | {e_y1:14.6f} | {e_y2:14.6f} | {note}")

    # B. Verify exact AMR offline sigma_0(delta, beta') and online omega(delta, beta')!
    def sigma0(d, bp):
        return (6.0 * bp * bp + 2.0 / d) / (6.0 * bp - d)

    def omega(d, bp):
        return (2.0 / d + d * bp) / (3.0 * bp - d)

    # 1. Minimize sigma0 = omega (single-target optimum c_AMR)
    best_single = (1e9, 0.0, 0.0)
    for i in range(5000, 15000):
        d = i / 10000.0
        # Solve sigma0(d, bp) = omega(d, bp) by bisection in bp > d/3
        lo = d / 3.0 + 1e-6
        hi = 2.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if omega(d, mid) > sigma0(d, mid):
                lo = mid
            else:
                hi = mid
        bp = 0.5 * (lo + hi)
        val = sigma0(d, bp)
        if val < best_single[0]:
            best_single = (val, d, bp)

    c_snfs = (32.0 / 9.0) ** (1.0 / 3.0)
    c_init_lim = (8.0 / 3.0) ** (1.0 / 3.0)

    def min_offline_for_online(target_omega):
        best = (1e9, 0.0, 0.0)
        for i in range(4000, 20000):
            d = i / 10000.0
            # omega(d, bp) = (2/d + d*bp)/(3*bp - d) = target_omega
            # => 2/d + d*bp = 3*target*bp - d*target
            # => bp * (3*target - d) = 2/d + d*target
            denom = 3.0 * target_omega - d
            if denom <= 0:
                continue
            bp = (2.0 / d + d * target_omega) / denom
            if bp <= d / 6.0:
                continue
            s0 = sigma0(d, bp)
            if s0 < best[0]:
                best = (s0, d, bp)
        return best

    off_snfs = min_offline_for_online(c_snfs)
    off_lim = min_offline_for_online(c_init_lim)

    # Also verify global minimum of sigma0(d, bp) == c_SNFS!
    best_s0 = (1e9, 0.0, 0.0)
    for i in range(4000, 20000):
        d = i / 10000.0
        # d/d(bp) sigma0 = 0 => 12*bp*(6*bp - d) - 6*(6*bp^2 + 2/d) = 0 => 36*bp^2 - 12*d*bp - 12/d = 0
        # => 3*bp^2 - d*bp - 1/d = 0
        bp = (d + math.sqrt(d * d + 12.0 / d)) / 6.0
        v = sigma0(d, bp)
        if v < best_s0[0]:
            best_s0 = (v, d, bp)

    print("\nB. Exact Verification of Theorem 3.1 AMR Tradeoff Constants (Table 1 / Fig 3):")
    print(f"  Global min of offline sigma_0: {best_s0[0]:.6f} (c_SNFS = {c_snfs:.6f}) at (d, bp)=({best_s0[1]:.4f}, {best_s0[2]:.4f})")
    print(f"  Thm 3.1(a) Single target:      c_AMR = {best_single[0]:.6f} at (d, bp)=({best_single[1]:.4f}, {best_single[2]:.4f})  [Paper: 1.5803 at (1.0205, 0.9602)]")
    print(f"  Thm 3.1(b) Online = c_SNFS:    offline = {off_snfs[0]:.6f}, queries = {off_snfs[2]:.4f}  [Paper: offline 1.5930, queries 0.9871]")
    print(f"  Thm 3.1(b) Online = (8/3)^1/3: offline = {off_lim[0]:.6f}, queries = {off_lim[2]:.4f}  [Paper: offline 1.6373, queries 1.0704]")


if __name__ == "__main__":
    reproduce_figure4(trials_per_w=2000)
    reproduce_1024bit_rsa_affine_simulation()
    reproduce_theorem31()
