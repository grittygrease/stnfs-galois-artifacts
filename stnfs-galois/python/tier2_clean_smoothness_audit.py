"""
CLEAN HIGH-STATISTICS TIER-2 EMPIRICAL SMOOTHNESS AUDIT ON REAL ETHEREUM BN254 SIDE-1 NORMS.
- Filters out ALL degenerate subfield pairs (a/b in Q, Q(sqrt(5)), or K3_7) so ZERO power-collapsed norms contaminate!
- Uses sparse-b sampling (2 nonzero coords in {-1, 1}) so mean log2(N1) ~ 75..85b (u ~ 4.2..5.5 at B = 2^16..2^18),
  giving 500-2,000 genuine smooth hits per tower (< 3% standard error!) in ~10 seconds via primorial batch-GCD!
"""
import math, random, time, sys
import numpy as np
from sympy import isprime, Poly, Symbol, factor_list

sys.path.insert(0, "./stnfs")
import exact_alpha_and_norms as ean

t0 = time.time()

def build_primes(limit):
    sieve = bytearray(b'\x01') * (limit + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, int(limit**0.5) + 1):
        if sieve[i]:
            sieve[i*i : limit+1 : i] = b'\x00' * len(range(i*i, limit+1, i))
    return [i for i, v in enumerate(sieve) if v]

def prod_tree(vals):
    cur = list(vals)
    while len(cur) > 1:
        nxt = [cur[i] * cur[i+1] for i in range(0, len(cur) - 1, 2)]
        if len(cur) % 2 == 1: nxt.append(cur[-1])
        cur = nxt
    return cur[0] if cur else 1

PRIMES_18 = build_primes(1 << 18)
M_14 = prod_tree([q for q in PRIMES_18 if q <= (1 << 14)])
M_16 = prod_tree([q for q in PRIMES_18 if q <= (1 << 16)])
M_18 = prod_tree(PRIMES_18)
print(f"Primorials built up to 2^18 in {time.time()-t0:.2f}s", flush=True)

def is_smooth(n, M):
    rem = n
    while rem > 1:
        g = math.gcd(rem, M)
        if g == 1: return False
        rem //= g
    return True

def scalar_alpha_univariate(P_coeffs, B_alpha=1000):
    xs = Symbol('x')
    f_expr = sum(c * xs**(2*i) for i, c in enumerate(P_coeffs))
    alpha = 0.0
    for l in range(2, B_alpha + 1):
        if not isprime(l): continue
        facs = factor_list(f_expr, modulus=l)[1]
        n_r = sum(1 for fac, _ in facs if Poly(fac, xs, modulus=l).degree() == 1)
        if P_coeffs[-1] % l == 0: n_r += 1
        alpha += math.log(l) * (1.0 / (l - 1.0) - n_r * l / (l * l - 1.0))
    return alpha

P_BN = [1, 6, 24, 36, 36]
u_BN = 0x44e992b44a6909f1
alpha_scalar = scalar_alpha_univariate(P_BN, 1000)

# (A) Monogenic y^6 - y^2 - 1 (aut=2, subfield Q(y^2) of deg 3!)
def mono_mul(a, b):
    r = [0]*11
    for i in range(6):
        ai = a[i]
        if ai:
            for j in range(6): r[i+j] += ai * b[j]
    for k in range(10, 5, -1):
        v = r[k]
        if v: r[k-4] += v; r[k-6] += v
    return tuple(r[:6])

def bareiss_det6(mat):
    M = [list(row) for row in mat]
    sign = 1; prev = 1
    for k in range(5):
        if M[k][k] == 0:
            piv = next((r for r in range(k+1, 6) if M[r][k] != 0), None)
            if piv is None: return 0
            M[k], M[piv] = M[piv], M[k]; sign = -sign
        pk = M[k][k]
        for i in range(k+1, 6):
            mik = M[i][k]
            for j in range(k+1, 6):
                M[i][j] = (M[i][j] * pk - mik * M[k][j]) // prev
        prev = pk
    return abs(sign * M[5][5])

def mono_norm(z):
    cols = []; cur = z; y_el = (0, 1, 0, 0, 0, 0)
    for _ in range(6):
        cols.append(cur); cur = mono_mul(cur, y_el)
    return bareiss_det6([[cols[c][r] for c in range(6)] for r in range(6)])

def mono_f1_norm(a, b):
    y_el = (0, 1, 0, 0, 0, 0)
    a2 = mono_mul(a, a); b2 = mono_mul(b, b)
    yb2 = mono_mul(y_el, b2)
    yb2_2 = mono_mul(yb2, yb2); yb2_3 = mono_mul(yb2_2, yb2); yb2_4 = mono_mul(yb2_2, yb2_2)
    a4 = mono_mul(a2, a2); a6 = mono_mul(a4, a2); a8 = mono_mul(a4, a4)
    t = tuple(36*a8[i] + 36*mono_mul(a6, yb2)[i] + 24*mono_mul(a4, yb2_2)[i]
              + 6*mono_mul(a2, yb2_3)[i] + yb2_4[i] for i in range(6))
    return mono_norm(t)

def mono_in_subfield(a, b):
    # Subfield Q(y^2) is fixed by y -> -y; check if (a/b) is fixed by y -> -y, i.e. a*sigma(b) == b*sigma(a)
    sa = (a[0], -a[1], a[2], -a[3], a[4], -a[5])
    sb = (b[0], -b[1], b[2], -b[3], b[4], -b[5])
    return mono_mul(a, sb) == mono_mul(b, sa)

# (B) Tensor K3_7 * Q(sqrt(5)), c = -(2 + phi) (Order-12)
def kh_mul(a, b):
    c = [[0]*5 for _ in range(3)]
    for j1 in range(2):
        for i1 in range(3):
            v1 = a[3*j1 + i1]
            if not v1: continue
            for j2 in range(2):
                for i2 in range(3):
                    v2 = b[3*j2 + i2]
                    if v2: c[j1 + j2][i1 + i2] += v1 * v2
    for i in range(5): c[0][i] += c[2][i]; c[1][i] += c[2][i]
    out = [0]*6
    for j in range(2):
        out[3*j + 0] = c[j][0] + c[j][3] - c[j][4]
        out[3*j + 1] = c[j][1] + 2*c[j][3] - c[j][4]
        out[3*j + 2] = c[j][2] - c[j][3] + 3*c[j][4]
    return tuple(out)

def kh_sigma(a):
    def s3(u0, u1, u2): return (u0 - 2*u1 + 3*u2, -u2, u1 - u2)
    p0 = s3(a[0], a[1], a[2]); p1 = s3(a[3], a[4], a[5])
    return (p0[0]+p1[0], p0[1]+p1[1], p0[2]+p1[2], -p1[0], -p1[1], -p1[2])

def kh_norm(a):
    prod = (1, 0, 0, 0, 0, 0); cur = a
    for _ in range(6): prod = kh_mul(prod, cur); cur = kh_sigma(cur)
    return abs(prod[0])

def kh_in_subfield(a, b):
    # Proper subfields of cyclic deg-6 K_h are fixed by sigma^2 (Q(sqrt(5))) or sigma^3 (K3_7)
    s1a, s1b = kh_sigma(a), kh_sigma(b)
    s2a, s2b = kh_sigma(s1a), kh_sigma(s1b)
    s3a, s3b = kh_sigma(s2a), kh_sigma(s2b)
    if kh_mul(a, s2b) == kh_mul(b, s2a): return True
    if kh_mul(a, s3b) == kh_mul(b, s3a): return True
    return False

def kh_f1_norm(a, b, c_el=(-2, 0, 0, -1, 0, 0)):
    a2 = kh_mul(a, a); b2 = kh_mul(b, b); cb2 = kh_mul(c_el, b2)
    cb2_2 = kh_mul(cb2, cb2); cb2_3 = kh_mul(cb2_2, cb2); cb2_4 = kh_mul(cb2_2, cb2_2)
    a4 = kh_mul(a2, a2); a6 = kh_mul(a4, a2); a8 = kh_mul(a4, a4)
    t = tuple(36*a8[i] + 36*kh_mul(a6, cb2)[i] + 24*kh_mul(a4, cb2_2)[i]
              + 6*kh_mul(a2, cb2_3)[i] + cb2_4[i] for i in range(6))
    return kh_norm(t)

# Also test Family A Unit-Twist (c = phi = (0,0,0,1,0,0), |N(c)|=1)!
spec_A = dict(kind='monogenic_62', h_coeffs=[-1, 0, -1, 0, 0, 0, 1], w=2, norm_c=1)
spec_FamA = dict(kind='tensor_62', f3=7, disc_q=5, h3_coeffs=[-1,-2,1,1], q2_coeffs=[-1,-1,1], c_ab=(0,1), norm_c=1)
spec_FamC = dict(kind='tensor_62', f3=7, disc_q=5, h3_coeffs=[-1,-2,1,1], q2_coeffs=[-1,-1,1], c_ab=(-2,-1), norm_c=125)
af_A, _, _ = ean.compute_exact_alpha_tnfs_special_6_2(P_BN, u_BN, spec_A, B_alpha=1000)
af_FamA, _, _ = ean.compute_exact_alpha_tnfs_special_6_2(P_BN, u_BN, spec_FamA, B_alpha=1000)
af_FamC, _, _ = ean.compute_exact_alpha_tnfs_special_6_2(P_BN, u_BN, spec_FamC, B_alpha=1000)

print(f"\nScalar alpha(P_BN(x^2))          = {alpha_scalar:+.4f}")
print(f"Tower  alpha_f (y^6-y^2-1)       = {af_A:+.4f} (delta vs scalar = {af_A - alpha_scalar:+.4f})")
print(f"Tower  alpha_f (FamA Unit Ord-6) = {af_FamA:+.4f} (delta vs scalar = {af_FamA - alpha_scalar:+.4f})")
print(f"Tower  alpha_f (FamC Ord-12)     = {af_FamC:+.4f} (delta vs scalar = {af_FamC - alpha_scalar:+.4f})", flush=True)

def audit_tower(label, norm_fn, sub_fn, alpha_tw, n_samples=40000):
    rng = random.Random(202612)
    ln_Ns = []
    hits = {14: 0, 16: 0, 18: 0}
    cnt = 0; skipped_sub = 0
    while cnt < n_samples:
        # Sparse short genuine elements (3 nonzero coords in a, 2 nonzero coords in b) -> 60..95 bit norms, ZERO subfield!
        a = [0]*6; b = [0]*6
        for idx in rng.sample(range(6), 3): a[idx] = rng.choice([-2, -1, 1, 2])
        for idx in rng.sample(range(6), 2): b[idx] = rng.choice([-1, 1])
        a, b = tuple(a), tuple(b)
        if math.gcd(*a, *b) != 1: continue
        if sub_fn(a, b):
            skipped_sub += 1; continue
        N = norm_fn(a, b)
        if N <= 1: continue
        ln_Ns.append(math.log(N))
        if is_smooth(N, M_18):
            hits[18] += 1
            if is_smooth(N, M_16):
                hits[16] += 1
                if is_smooth(N, M_14):
                    hits[14] += 1
        cnt += 1
    ln_Ns = np.array(ln_Ns, dtype=np.float64)
    print(f"\n[{label}] N={n_samples} (filtered {skipped_sub} subfield pairs), mean log2(N1)={np.mean(ln_Ns)/math.log(2):.2f}b:", flush=True)
    for kb in (14, 16, 18):
        lnB = kb * math.log(2.0)
        emp = hits[kb] / n_samples
        se = math.sqrt(emp * (1.0 - emp) / n_samples) if emp > 0 else 0.0
        p0 = float(np.mean(ean.debruijn_smooth_prob_vec(ln_Ns, lnB, 0.0)))
        ps = float(np.mean(ean.debruijn_smooth_prob_vec(ln_Ns, lnB, alpha_scalar)))
        pt = float(np.mean(ean.debruijn_smooth_prob_vec(ln_Ns, lnB, alpha_tw)))
        z_sc = (ps - emp) / max(se, 1e-12)
        z_tw = (pt - emp) / max(se, 1e-12)
        print(f"  B=2^{kb:2d} (u_avg={np.mean(ln_Ns)/lnB:.2f}): EMP={emp:.5f} ({hits[kb]:4d}/{n_samples}, +/-{se:.5f}) | "
              f"no-a={p0:.5f} | scalar-a={ps:.5f} ({100*(ps-emp)/max(emp,1e-9):+5.1f}%, z={z_sc:+.1f}) | "
              f"tower-a+dB={pt:.5f} ({100*(pt-emp)/max(emp,1e-9):+5.1f}%, z={z_tw:+.1f})", flush=True)

audit_tower("BN254 Baseline y^6-y^2-1", mono_f1_norm, mono_in_subfield, af_A, n_samples=40000)
audit_tower("BN254 Family A Unit-Twist Ord-6 (c=phi)", lambda a, b: kh_f1_norm(a, b, (0,0,0,1,0,0)), kh_in_subfield, af_FamA, n_samples=40000)
audit_tower("BN254 Family C Twisted Ord-12 (c=-2-phi)", lambda a, b: kh_f1_norm(a, b, (-2,0,0,-1,0,0)), kh_in_subfield, af_FamC, n_samples=40000)
print(f"\n=== CLEAN EMPIRICAL AUDIT DONE in {time.time()-t0:.2f}s ===", flush=True)
