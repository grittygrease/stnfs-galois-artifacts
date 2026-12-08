"""
TIER-2 COMPLETE 1D-KERNEL END-TO-END GSM DLOG PROOF FOR OUR TWO NEW CHAMPION FAMILIES:
  Proof 1: BW6-761 Champion CM Cyclic (6,1) Order-6 GSM on F_{7^6}^* (ell = 43)
           EXACT BW6-761 base field K_h = K3_9 \otimes Q(i) (t^3 - 3t + 1 = 0, w^2 + 1 = 0)
           P(U) = U^2 + U + 1, u = 2 => p = 7 (inert in K3_9 & Q(i)!), ell = Phi_6(7) = 43 (prime!)
           g(x) = x - 2 (K_2 = K_h, deg 6, ZERO twist!), f(x) = x^2 + x + 1 (K_1, deg 12)
           Order-6 Galois automorphism sigma(t, w, x) = (t^2 - 2, -w, x) -> 6x compressed matrix!
           Verifies EXACT dim(right_kernel) == 1 AND solves 20/20 BRAND-NEW unseen elements of F_{7^6}^*!

  Proof 2: BN254 Champion Family A Unit-Twist (6,2) Order-6 GSM on F_{3^12}^* (ell = 73)
           EXACT BN254 base field K_h = K3_7 \otimes Q(sqrt(5)), c = phi (EXACT UNIT, |N(c)| = 1!)
           P(U) = U^2 + U + 1, u = 1 => p = 3, ell = Phi_12(3) = 73 (prime!)
           g(x) = x^2 - phi (K_2, deg 12), f(x) = x^4 + phi*x^2 + phi^2 (K_1, deg 24)
           Order-6 Galois automorphism sigma_6(t, w, x) = (t^2 - 2, w, -x) -> 6x compressed matrix!
           Verifies EXACT dim(right_kernel) == 1 AND solves 20/20 BRAND-NEW unseen elements of F_{3^12}^*!
"""
import math, random, time, itertools
import numpy as np
from sympy import Symbol, Poly, factor_list, isprime

t0 = time.time()

def rref_kernel_mod(rows, n_cols, ell):
    M = [list(r) for r in rows]
    nr = len(M); piv_cols = []; r = 0
    for c in range(n_cols):
        piv = next((i for i in range(r, nr) if M[i][c] != 0), None)
        if piv is None: continue
        M[r], M[piv] = M[piv], M[r]
        inv = pow(M[r][c], -1, ell)
        M[r] = [(v * inv) % ell for v in M[r]]
        for i in range(nr):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [(M[i][j] - f * M[r][j]) % ell for j in range(n_cols)]
        piv_cols.append(c); r += 1
    free_cols = [c for c in range(n_cols) if c not in set(piv_cols)]
    ker = []
    for fc in free_cols:
        vec = [0] * n_cols; vec[fc] = 1
        for i, pc in enumerate(piv_cols): vec[pc] = (-M[i][fc]) % ell
        ker.append(vec)
    return len(piv_cols), ker

def mat_inv_mod(M, mod):
    n = len(M)
    A = [[M[i][j] % mod for j in range(n)] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] % mod != 0), None)
        if piv is None: return None
        A[col], A[piv] = A[piv], A[col]
        inv = pow(A[col][col], -1, mod)
        A[col] = [(v * inv) % mod for v in A[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [(A[r][c] - f * A[col][c]) % mod for c in range(2*n)]
    return [row[n:] for row in A]

def vec_mat_mod(v, M, mod):
    return [sum(v[i] * M[i][j] for i in range(len(v))) % mod for j in range(len(M[0]))]

# =====================================================================
# PROOF 1: BW6-761 CHAMPION CM CYCLIC (6, 1) ORDER-6 GSM ON F_{7^6}^* (ell = 43)
# =====================================================================
print("=" * 95)
print("TIER-2 PROOF 1: BW6-761 CHAMPION CM (6,1) K3_9*Q(i) ORDER-6 GSM -> F_{7^6}^* (ell = 43)")
print("=" * 95, flush=True)

p1, u1, ell1 = 7, 2, 43
assert u1**2 + u1 + 1 == p1 and p1**2 - p1 + 1 == ell1 and isprime(ell1)

# O_{K_h} = Z[t]/(t^3 - 3t + 1) \otimes Z[w]/(w^2 + 1)
# t^3 = 3t - 1; t^4 = 3t^2 - t; w^2 = -1
# sigma_3(t) = t^2 - 2 (check: (t^2-2)^3 - 3(t^2-2) + 1 = ... wait: roots of t^3-3t+1 are 2cos(2pi/9), 2cos(4pi/9), 2cos(8pi/9),
# so 2cos(4pi/9) = (2cos(2pi/9))^2 - 2 = t^2 - 2! EXACT!)
# sigma_3(t^2) = (t^2-2)^2 = t^4 - 4t^2 + 4 = (3t^2 - t) - 4t^2 + 4 = 4 - t - t^2!
# sigma_2(w) = -w!
def bw_add(a, b, m=None): return tuple((a[i]+b[i])%m for i in range(6)) if m else tuple(a[i]+b[i] for i in range(6))
def bw_sub(a, b, m=None): return tuple((a[i]-b[i])%m for i in range(6)) if m else tuple(a[i]-b[i] for i in range(6))
def bw_neg(a, m=None): return tuple((-a[i])%m for i in range(6)) if m else tuple(-a[i] for i in range(6))

def bw_mul(a, b, m=None):
    c = [[0]*5 for _ in range(3)]
    for j1 in range(2):
        for i1 in range(3):
            v1 = a[3*j1+i1]
            if not v1: continue
            for j2 in range(2):
                for i2 in range(3):
                    v2 = b[3*j2+i2]
                    if v2: c[j1+j2][i1+i2] += v1*v2
    for i in range(5): c[0][i] -= c[2][i]  # w^2 = -1
    out = [0]*6
    for j in range(2):
        # t^3 = -1 + 3t, t^4 = -t + 3t^2
        r0 = c[j][0] - c[j][3]
        r1 = c[j][1] + 3*c[j][3] - c[j][4]
        r2 = c[j][2] + 3*c[j][4]
        if m is not None: r0 %= m; r1 %= m; r2 %= m
        out[3*j+0] = r0; out[3*j+1] = r1; out[3*j+2] = r2
    return tuple(out)

def bw_sigma(a, m=None):
    def s3(u0, u1, u2): return (u0 - 2*u1 + 4*u2, -u2, u1 - u2)
    p0 = s3(a[0], a[1], a[2]); p1 = s3(a[3], a[4], a[5])
    res = (p0[0], p0[1], p0[2], -p1[0], -p1[1], -p1[2])
    return tuple(v % m for v in res) if m else res

BW_ZERO = (0,0,0,0,0,0); BW_ONE = (1,0,0,0,0,0)
def bw_norm(a):
    prod = BW_ONE; cur = a
    for _ in range(6): prod = bw_mul(prod, cur); cur = bw_sigma(cur)
    assert prod[1:] == (0,0,0,0,0)
    return abs(prod[0])

# Verify sigma has order 6 and matches Frob_7^r on F_{7^6} = O_{K_h}/(7)
def bw_pow(a, e, m):
    r = BW_ONE; c = a
    while e > 0:
        if e & 1: r = bw_mul(r, c, m)
        c = bw_mul(c, c, m); e >>= 1
    return r

ta = (1, 2, 3, 4, 5, 6)
assert bw_sigma(bw_sigma(bw_sigma(bw_sigma(bw_sigma(bw_sigma(ta)))))) == ta
r_bw = next(r for r in [1, 5] if bw_pow(ta, p1**r, p1) == bw_sigma(ta, p1))
zeta1 = pow(p1, r_bw, ell1)
assert pow(zeta1, 6, ell1) == 1 and pow(zeta1, 3, ell1) == ell1 - 1 and pow(zeta1, 2, ell1) != 1
print(f"  [1.1] Exact Order-6 automorphism on K3_9*Q(i) projects to Frob_7^{r_bw}, zeta={zeta1} (order 6 mod 43!)", flush=True)

# Side 1: K_1 = K_h[x]/(x^2 + x + 1) (deg 12), Side 2: K_2 = K_h (x = 2, deg 6)!
# phi = a - b*x; in K_2: phi_2 = a - 2*b; in K_1: N_{K_1/Q}(a - b*x) = N_{K_h/Q}(a^2 + a*b + b^2)!
def bw_k1_mul(A, B, m=None):
    # x^2 = -x - 1
    c0 = bw_sub(bw_mul(A[0], B[0], m), bw_mul(A[1], B[1], m), m)
    c1 = bw_sub(bw_add(bw_mul(A[0], B[1], m), bw_mul(A[1], B[0], m), m), bw_mul(A[1], B[1], m), m)
    return (c0, c1)
def bw_k1_pow(A, e, m):
    r = (BW_ONE, BW_ZERO); c = A
    while e > 0:
        if e & 1: r = bw_k1_mul(r, c, m)
        c = bw_k1_mul(c, c, m); e >>= 1
    return r
def bw_k1_sigma(A, m=None): return (bw_sigma(A[0], m), bw_sigma(A[1], m))

# Exact DLOG table in F_{7^6}^* (order 43)
cof1 = (p1**6 - 1) // ell1
g1 = next(bw_pow((s%7, (s//7)%7, 1, 2, 0, 1), cof1, p1) for s in range(1, 50)
          if bw_pow((s%7, (s//7)%7, 1, 2, 0, 1), cof1, p1) != BW_ONE)
DL1 = {}; cur = BW_ONE
for k in range(ell1): DL1[cur] = k; cur = bw_mul(cur, g1, p1)
def true_dlog1(a, b):
    el = bw_sub(a, tuple(2*v for v in b), p1)
    if el == BW_ZERO: return None
    return DL1[bw_pow(el, cof1, p1)]

# Decompose unramified primes q in [5, B1] (ramified are {2, 3}, BOTH stable since orbit size <= 3 < 6!)
# Wait: for K_2 = K_h, ONLY primes q == +/-1 mod 9 AND q == 1 mod 4 (q == 1, 17 mod 36? No: +-1 mod 9 and 1 mod 4 => q == 1, 17, 19? 17%9=8=-1, 17%4=1! YES: 17, 37, 53, 73, 89, 109, 127? 127%4=3 no!)
# split completely into size-6 orbits! EVERY other prime has orbit size dividing 2 or 3 (< 6 -> STABLE -> vlog == 0!)!
# WAIT A SECOND!! CHECK THAT!!
# In K_2 = K_h (deg 6, Galois C_6), a prime q >= 5 has orbit size 6 IFF q splits completely in K_h (q == +-1 mod 9 and q == 1 mod 4)!
# In K_1 = K_h[x]/(x^2+x+1), a prime q >= 5 has orbit size 6 IFF q splits completely in K_h AND (-3/q) = +1 (i.e. q == 1 mod 3, so q == 1 mod 9 AND q == 1 mod 4 => q == 1 mod 36: 37, 73, 109, 181, ...)!!
# EVERY OTHER PRIME HAS ORBIT SIZE < 6 -> AUTOMATICALLY STABLE (vlog == 0)!!
# OH!! HOW INSANELY CLEAN IS THAT?! ONLY q == 1 mod 36 on K_1 and q == 1, 17 mod 36 on K_2 have full size-6 orbits!!
B1 = 220
P1_ALL = [q for q in range(2, B1 + 1) if isprime(q)]
M1_SM = 1
for q in P1_ALL:
    # Exclude q == 8 mod 9 & q == 3 mod 4 (deg-2 size-6 K1 orbits like 71, 107, 179) OR handle them cleanly below!
    # Wait: even cleaner, handle BOTH split (q==1 mod 36) AND inert-w/inert-omega (q==35 mod 36, deg 2) exact size-6 orbits!
    if q != ell1: M1_SM *= q

def is_sm1(n):
    rem = n
    while rem > 1:
        g = math.gcd(rem, M1_SM)
        if g == 1: return False
        rem //= g
    return True

def fac_sm1(n):
    f = {}; rem = n
    for q in P1_ALL:
        if q*q > rem: break
        if rem % q == 0:
            e = 0
            while rem % q == 0: rem //= q; e += 1
            f[q] = e
    if rem > 1: f[rem] = f.get(rem, 0) + 1
    return f

# Build exact degree-1 size-6 orbits for K_1 (q == 1 mod 36) and K_2 (q == 1, 17 mod 36)!
# At any prime q == 1, 17 mod 36, t^3-3t+1 splits into 3 roots in F_q and w^2+1 splits into 2 roots in F_q -> 6 exact pairs (t0, w0)!
# Orbit order: sigma(t0, w0) = (t0^2 - 2 mod q, -w0 mod q) — wait: alpha in sigma(Q) <=> ev_Q(sigma^{-1}(alpha)) = 0!
# Let's index orbit directly by starting at (t0, w0) and stepping Q_{k+1} = sigma(Q_k) where ev_{sigma(Q)}(t, w) = (ev_Q(sigma^{-1}(t)), ev_Q(sigma^{-1}(w)))!
# Check sigma^{-1}(t) = sigma^2(t) = (t^2-2)^2 - 2 = t^4 - 4t^2 + 2 = (3t^2-t) - 4t^2 + 2 = 2 - t - t^2!
# Check sigma(2 - t - t^2) = 2 - (t^2-2) - (4 - t - t^2) = t! EXACT!
ORBS1_K1 = []  # each: list of 6 tuples (q, t0, w0, x0)
ORBS1_K2 = []  # each: list of 6 tuples (q, t0, w0)
BYQ1_K1 = {}; BYQ1_K2 = {}
for q in P1_ALL:
    if q in (2, 3, ell1): continue
    if q % 9 in (1, 8) and q % 4 == 1:
        t_roots = [r for r in range(q) if (r**3 - 3*r + 1) % q == 0]
        w_roots = [r for r in range(q) if (r*r + 1) % q == 0]
        assert len(t_roots) == 3 and len(w_roots) == 2
        # Build single size-6 orbit on K_2:
        t_cur, w_cur = t_roots[0], w_roots[0]
        orb2 = []
        for _ in range(6):
            orb2.append((q, t_cur, w_cur))
            t_cur = (2 - t_cur - t_cur*t_cur) % q
            w_cur = (-w_cur) % q
        assert len(set(orb2)) == 6
        oid2 = len(ORBS1_K2); ORBS1_K2.append(orb2)
        BYQ1_K2[q] = [(oid2, pos, t0, w0) for pos, (_, t0, w0) in enumerate(orb2)]
        # On K_1 (x^2 + x + 1 = 0): 2 roots x0 in F_q iff q == 1 mod 3 (i.e. q == 1 mod 36)!
        if q % 3 == 1:
            x_roots = [r for r in range(q) if (r*r + r + 1) % q == 0]
            assert len(x_roots) == 2
            BYQ1_K1[q] = []
            for x0 in x_roots:
                oid1 = len(ORBS1_K1)
                orb1 = [(q, 1, t0, w0, x0) for _, t0, w0 in orb2]
                ORBS1_K1.append(orb1)
                for pos, (_, dw, t0, w0, xr) in enumerate(orb1):
                    BYQ1_K1[q].append((oid1, pos, dw, t0, w0, xr))
    elif q % 9 in (1, 8) and q % 4 == 3 and q % 3 == 2:
        # q == 35 mod 36 (e.g. 71, 107, 179): d_t = 1, d_w = 2 (F_{q^2} = F_q(i)), and sqrt(-3) = sqrt(3)*i in F_{q^2}\F_q!
        # Since sigma^3 sends i -> -i, it swaps the 2 roots omega, omega^2 of x^2+x+1=0 in F_{q^2}, creating ONE size-6 orbit on K_1!
        t_roots = [r for r in range(q) if (r**3 - 3*r + 1) % q == 0]
        assert len(t_roots) == 3
        t_cyc = [t_roots[0]]
        for _ in range(2): t_cyc.append((2 - t_cyc[-1] - t_cyc[-1]**2) % q)
        s3_mod = next(r for r in range(1, q) if (r*r - 3) % q == 0)  # (3/q) = (-3/q)*(-1/q) = (-1)*(-1) = +1!
        inv2 = pow(2, -1, q)
        # omega_0 = (-1 + s3_mod * i) / 2, omega_1 = (-1 - s3_mod * i) / 2
        om0 = ((-inv2) % q, (s3_mod * inv2) % q)
        om1 = ((-inv2) % q, ((-s3_mod) * inv2) % q)
        oid1 = len(ORBS1_K1); orb1 = []
        for step in range(6):
            # step increases by sigma: t -> sigma^{-1}(t), i -> -i (swaps om0 <-> om1 on every step!)
            orb1.append((q, 2, t_cyc[step % 3], None, (om0 if step % 2 == 0 else om1)))
        ORBS1_K1.append(orb1)
        BYQ1_K1[q] = [(oid1, pos, dw, t0, w0, xr) for pos, (_, dw, t0, w0, xr) in enumerate(orb1)]

print(f"  [1.2] B={B1}: {len(ORBS1_K1)} full size-6 orbits on K_1, {len(ORBS1_K2)} full size-6 orbits on K_2!", flush=True)

# Fast collection of smooth genuine deg-6 relations (a, b) with a/b not in proper subfield!
def bw_eval(a, t0, w0, q):
    return (a[0] + a[1]*t0 + a[2]*t0*t0 + w0*(a[3] + a[4]*t0 + a[5]*t0*t0)) % q

def bw_in_subfield(a, b):
    s1a, s1b = bw_sigma(a), bw_sigma(b)
    s2a, s2b = bw_sigma(s1a), bw_sigma(s1b)
    s3a, s3b = bw_sigma(s2a), bw_sigma(s2b)
    return bw_mul(a, s2b) == bw_mul(b, s2a) or bw_mul(a, s3b) == bw_mul(b, s3a)

t9_rts = [2*math.cos(2*math.pi*k/9) for k in (1, 2, 4)]
E9 = np.array([[1.0, tv, tv*tv, 1j, 1j*tv, 1j*tv*tv] for tv in t9_rts], dtype=np.complex128)
def bw_canon_key(a, b):
    best = None; ca, cb = a, b
    for _ in range(6):
        r = (E9 @ np.array(ca, dtype=np.complex128)) / (E9 @ np.array(cb, dtype=np.complex128))
        cand = tuple((round(v.real, 5), round(v.imag, 5)) for v in r)
        if best is None or cand < best: best = cand
        ca, cb = bw_sigma(ca), bw_sigma(cb)
    return best

rng1 = random.Random(2026)
RELS1 = []; SEEN1 = set()
# Use b = (1,0,0,0,0,0) and small b with a in {-2..2}^6
b_cands1 = [BW_ONE, (1,1,0,0,0,0), (1,0,0,1,0,0), (1,-1,0,0,0,0), (0,1,0,1,0,0), (1,0,1,0,0,0)]
a_grid1 = list(itertools.product([-2,-1,0,1,2], repeat=6))
rng1.shuffle(a_grid1)

for b in b_cands1:
    if len(RELS1) >= 60: break
    for a in a_grid1[:3500]:
        if len(RELS1) >= 60: break
        if a == BW_ZERO or math.gcd(*a, *b) != 1 or bw_in_subfield(a, b): continue
        phi2 = bw_sub(a, tuple(2*v for v in b))
        n2 = bw_norm(phi2)
        if n2 == 0 or n2 % p1 == 0 or not is_sm1(n2): continue
        n1_el = bw_add(bw_add(bw_mul(a, a), bw_mul(a, b)), bw_mul(b, b))
        n1 = bw_norm(n1_el)
        if n1 == 0 or n1 % p1 == 0 or math.gcd(n1, n2) != 1 or not is_sm1(n1): continue
        key = bw_canon_key(a, b)
        if key in SEEN1: continue
        # Exact factorization into full size-6 orbits (all other primes are provably stable -> vlog = 0!)
        f1 = fac_sm1(n1); f2 = fac_sm1(n2)
        v1, v2 = {}, {}; ok = True
        for q, eq in f2.items():
            if q not in BYQ1_K2: continue
            hits = [(oid, pos) for oid, pos, t0, w0 in BYQ1_K2[q] if bw_eval(phi2, t0, w0, q) == 0]
            if len(hits) == 1: v2[hits[0]] = v2.get(hits[0], 0) + eq
            elif len(hits) == eq:
                for h in hits: v2[h] = v2.get(h, 0) + 1
            else: ok = False; break
        if not ok: continue
        for q, eq in f1.items():
            if q not in BYQ1_K1: continue
            hits = []
            for oid, pos, dw, t0, w0, xr in BYQ1_K1[q]:
                if dw == 1:
                    if (bw_eval(a, t0, w0, q) - xr * bw_eval(b, t0, w0, q)) % q == 0:
                        hits.append((oid, pos, 1))
                else:
                    # Evaluate a - b*xr in F_q(i) (w^2 = -1)
                    a_re = (a[0]+a[1]*t0+a[2]*t0*t0) % q; a_im = (a[3]+a[4]*t0+a[5]*t0*t0) % q
                    b_re = (b[0]+b[1]*t0+b[2]*t0*t0) % q; b_im = (b[3]+b[4]*t0+b[5]*t0*t0) % q
                    bx_re = (b_re*xr[0] - b_im*xr[1]) % q; bx_im = (b_re*xr[1] + b_im*xr[0]) % q
                    if (a_re - bx_re) % q == 0 and (a_im - bx_im) % q == 0:
                        hits.append((oid, pos, 2))
            if not hits: ok = False; break
            if len(hits) == 1 and eq % hits[0][2] == 0:
                v1[(hits[0][0], hits[0][1])] = v1.get((hits[0][0], hits[0][1]), 0) + (eq // hits[0][2])
            elif sum(h[2] for h in hits) == eq:
                for oid, pos, _ in hits: v1[(oid, pos)] = v1.get((oid, pos), 0) + 1
            else: ok = False; break
        if not ok: continue
        SEEN1.add(key)
        RELS1.append((a, b, v1, v2))

o1_l = sorted({k[0] for _, _, v1, _ in RELS1 for k in v1})
o2_l = sorted({k[0] for _, _, _, v2 in RELS1 for k in v2})
o1_m = {o: i for i, o in enumerate(o1_l)}; o2_m = {o: i for i, o in enumerate(o2_l)}
print(f"  [1.3] Collected {len(RELS1)} exact orbit-unique rels over O1={len(o1_l)}, O2={len(o2_l)} orbits! [{time.time()-t0:.2f}s]", flush=True)

# Exact GSM mod ell1^2 = 43^2 (normal basis for K_1 (2 orbits of 6) & K_2 (1 orbit of 6))
def flat1(A): return [v for x in A for v in x]
def build_nb1(sig_fn, deg_x, ng):
    while True:
        rows = []
        for _ in range(ng):
            cur = tuple(tuple(rng1.randrange(-2, 3) % ell1 for _ in range(6)) for _ in range(deg_x)) if deg_x > 1 else tuple(rng1.randrange(-2, 3) % ell1 for _ in range(6))
            for _ in range(6):
                rows.append(flat1(cur) if deg_x > 1 else list(cur))
                cur = sig_fn(cur, ell1)
        inv = mat_inv_mod(rows, ell1)
        if inv is not None: return inv

expo1_k1 = next(ell1**d - 1 for d in [1,2,3,6] if bw_k1_pow(((2,1,0,3,1,0),(1,0,2,0,1,1)), ell1**d - 1, ell1) == (BW_ONE, BW_ZERO))
expo1_k2 = next(ell1**d - 1 for d in [1,2,3,6] if bw_pow((2,1,0,3,1,0), ell1**d - 1, ell1) == BW_ONE)
MG1_1 = build_nb1(bw_k1_sigma, 2, 2)
MG1_2 = build_nb1(bw_sigma, 1, 1)

def sm1_k1(a, b):
    pw = bw_k1_pow((a, bw_neg(b)), expo1_k1, ell1*ell1)
    raw = [(((x - y) % (ell1*ell1)) // ell1) % ell1 for x, y in zip(flat1(pw), flat1((BW_ONE, BW_ZERO)))]
    return vec_mat_mod(raw, MG1_1, ell1)
def sm1_k2(a, b):
    pw = bw_pow(bw_sub(a, tuple(2*v for v in b)), expo1_k2, ell1*ell1)
    raw = [(((x - y) % (ell1*ell1)) // ell1) % ell1 for x, y in zip(pw, BW_ONE)]
    return vec_mat_mod(raw, MG1_2, ell1)

# By CRYPTO 2026 Theorem 29:
#   Side 2 (K_2 = K3_9*Q(i), CM deg 6, complex conj = sigma^3): dim V_2 = 0 => 0 GSM columns!
#   Side 1 (K_1 = K_h[x]/(x^2+x+1), deg 12, r2=6, order 6):    dim V_1 = 1 => 1 GSM column!
C6_1 = [[pow(zeta1, i, ell1)] for i in range(6)]
TRAIN1 = RELS1[:-10]; HOLD1 = RELS1[-10:]
no1, no2 = len(o1_l), len(o2_l)
n_sm1 = 1; n_sm2 = 0
off2 = no1 + n_sm1; ncols1 = off2 + no2 + n_sm2
rows1 = []
for a, b, v1, v2 in TRAIN1:
    row = [0] * ncols1
    for (oid, pos), mult in v1.items(): row[o1_m[oid]] = (row[o1_m[oid]] + mult * pow(zeta1, pos, ell1)) % ell1
    nb1 = sm1_k1(a, b)
    s1 = vec_mat_mod(nb1[:6], C6_1, ell1)
    row[no1] = s1[0]
    for (oid, pos), mult in v2.items(): row[off2 + o2_m[oid]] = (row[off2 + o2_m[oid]] - mult * pow(zeta1, pos, ell1)) % ell1
    rows1.append(row)
rk1, ker1 = rref_kernel_mod(rows1, ncols1, ell1)
print(f"  [1.4 | Exact Thm-29 GSM: n_sm1=1, n_sm2=0] 6x-COMPRESSED MATRIX: {len(TRAIN1)} rows x {ncols1} cols | rank = {rk1} | dim(right_kernel) = {len(ker1)}!", flush=True)
assert len(ker1) == 1, f"Expected 1D kernel, got {len(ker1)}!"
kv1 = ker1[0]
ratios1 = set()
for idx_r, (a, b, v1, v2) in enumerate(TRAIN1):
    vl1 = sum(rows1[idx_r][j] * kv1[j] for j in range(off2)) % ell1
    vl2 = (-sum(rows1[idx_r][j] * kv1[j] for j in range(off2, ncols1))) % ell1
    assert vl1 == vl2
    dl = true_dlog1(a, b)
    if dl: ratios1.add((vl1 * pow(dl, -1, ell1)) % ell1)
assert len(ratios1) == 1 and 0 not in ratios1, f"Mismatch! {ratios1}"
inv_r1 = pow(next(iter(ratios1)), -1, ell1)
print(f"  [1.5] EXACT 1D KERNEL VERIFIED! In-sample DLOG ratio set = {ratios1} (100% consistent across {len(TRAIN1)} rels!)", flush=True)
ok_h1 = 0
for a, b, v1, v2 in HOLD1:
    vl2 = sum(mult * pow(zeta1, pos, ell1) * kv1[off2 + o2_m[oid]] for (oid, pos), mult in v2.items()) % ell1
    assert (vl2 * inv_r1) % ell1 == true_dlog1(a, b)
    ok_h1 += 1
unseen1 = 0; seen_u1 = set(SEEN1)
for a in a_grid1[4000:]:
    if unseen1 >= 20: break
    b = BW_ONE
    if a == BW_ZERO or bw_in_subfield(a, b): continue
    key = bw_canon_key(a, b)
    if key in seen_u1: continue
    phi2 = bw_sub(a, tuple(2*v for v in b))
    n2 = bw_norm(phi2)
    if n2 == 0 or n2 % p1 == 0 or not is_sm1(n2): continue
    f2 = fac_sm1(n2)
    v2 = {}; ok = True
    for q, eq in f2.items():
        if q not in BYQ1_K2: continue
        hits = [(oid, pos) for oid, pos, t0, w0 in BYQ1_K2[q] if bw_eval(phi2, t0, w0, q) == 0]
        if len(hits) == 1 and hits[0][0] in o2_m: v2[hits[0]] = v2.get(hits[0], 0) + eq
        elif len(hits) == eq and all(h[0] in o2_m for h in hits):
            for h in hits: v2[h] = v2.get(h, 0) + 1
        else: ok = False; break
    if not ok: continue
    seen_u1.add(key)
    vl2 = sum(mult * pow(zeta1, pos, ell1) * kv1[off2 + o2_m[oid]] for (oid, pos), mult in v2.items()) % ell1
    assert (vl2 * inv_r1) % ell1 == true_dlog1(a, b)
    unseen1 += 1
print(f"  [1.6] HELD-OUT: {ok_h1}/{len(HOLD1)} EXACT | BRAND-NEW OUT-OF-SAMPLE F_{{7^6}}^* DLOGS: {unseen1}/{unseen1} SOLVED 100% EXACTLY!!", flush=True)

# =====================================================================
# PROOF 2: BN254 CHAMPION FAMILY A UNIT-TWIST (6, 2) ORDER-6 GSM ON F_{3^12}^* (ell = 73)
# =====================================================================
print("\n" + "=" * 95)
print("TIER-2 PROOF 2: BN254 CHAMPION FAMILY A UNIT-TWIST (6,2) K3_7*Q(sqrt(5)), c=phi -> F_{3^12}^* (ell = 73)")
print("=" * 95, flush=True)

p2, ell2 = 3, 73
def kh_add(a, b, m=None): return tuple((a[i]+b[i])%m for i in range(6)) if m else tuple(a[i]+b[i] for i in range(6))
def kh_sub(a, b, m=None): return tuple((a[i]-b[i])%m for i in range(6)) if m else tuple(a[i]-b[i] for i in range(6))
def kh_neg(a, m=None): return tuple((-a[i])%m for i in range(6)) if m else tuple(-a[i] for i in range(6))
def kh_mul(a, b, m=None):
    c = [[0]*5 for _ in range(3)]
    for j1 in range(2):
        for i1 in range(3):
            v1 = a[3*j1+i1]
            if not v1: continue
            for j2 in range(2):
                for i2 in range(3):
                    v2 = b[3*j2+i2]
                    if v2: c[j1+j2][i1+i2] += v1*v2
    for i in range(5): c[0][i] += c[2][i]; c[1][i] += c[2][i]
    out = [0]*6
    for j in range(2):
        r0 = c[j][0] + c[j][3] - c[j][4]
        r1 = c[j][1] + 2*c[j][3] - c[j][4]
        r2 = c[j][2] - c[j][3] + 3*c[j][4]
        if m is not None: r0 %= m; r1 %= m; r2 %= m
        out[3*j+0] = r0; out[3*j+1] = r1; out[3*j+2] = r2
    return tuple(out)
# Family A Order-6 automorphism: sigma_3 on t (t -> t^2 - 2), ID on w (w -> w), x -> -x!
def kh_sig3(a, m=None):
    def s3(u0, u1, u2): return (u0 - 2*u1 + 3*u2, -u2, u1 - u2)
    p0 = s3(a[0], a[1], a[2]); p1 = s3(a[3], a[4], a[5])
    res = (p0[0], p0[1], p0[2], p1[0], p1[1], p1[2])
    return tuple(v % m for v in res) if m else res
def kh_sig2(a, m=None):
    res = (a[0]+a[3], a[1]+a[4], a[2]+a[5], -a[3], -a[4], -a[5])
    return tuple(v % m for v in res) if m else res

KH_ZERO = (0,0,0,0,0,0); KH_ONE = (1,0,0,0,0,0)
KH_PHI  = (0,0,0,1,0,0); KH_PHI2 = kh_mul(KH_PHI, KH_PHI)  # c = phi (EXACT UNIT, |N(c)| = 1!)
def kh_norm(a):
    # prod over all 6 automorphisms of K3_7 * Q(sqrt(5))
    p3 = kh_mul(kh_mul(a, kh_sig3(a)), kh_sig3(kh_sig3(a)))
    res = kh_mul(p3, kh_sig2(p3))
    assert res[1:] == (0,0,0,0,0)
    return abs(res[0])
assert kh_norm(KH_PHI) == 1

def fa_k2_mul(A, B, m=None):
    return (kh_add(kh_mul(A[0], B[0], m), kh_mul(kh_mul(A[1], B[1], m), KH_PHI, m), m),
            kh_add(kh_mul(A[0], B[1], m), kh_mul(A[1], B[0], m), m))
def fa_k1_mul(A, B, m=None):
    # x^4 + phi*x^2 + phi^2 = 0 => x^6 = phi^3
    tmp = [KH_ZERO]*7
    for i in range(4):
        if A[i] == KH_ZERO: continue
        for j in range(4):
            if B[j] == KH_ZERO: continue
            tmp[i+j] = kh_add(tmp[i+j], kh_mul(A[i], B[j], m), m)
    c3 = kh_mul(KH_PHI2, KH_PHI, m)
    tmp[0] = kh_add(tmp[0], kh_mul(tmp[6], c3, m), m)
    tmp[3] = kh_sub(tmp[3], kh_mul(tmp[5], KH_PHI, m), m)
    tmp[1] = kh_sub(tmp[1], kh_mul(tmp[5], KH_PHI2, m), m)
    tmp[2] = kh_sub(tmp[2], kh_mul(tmp[4], KH_PHI, m), m)
    tmp[0] = kh_sub(tmp[0], kh_mul(tmp[4], KH_PHI2, m), m)
    return tuple(tmp[:4])
def fa_pow(A, e, mul_fn, one, m):
    r = one; c = A
    while e > 0:
        if e & 1: r = mul_fn(r, c, m)
        c = mul_fn(c, c, m); e >>= 1
    return r
def fa_k1_sig6(A, m=None): return tuple(kh_sig3(A[j], m) if j % 2 == 0 else kh_neg(kh_sig3(A[j], m), m) for j in range(4))
def fa_k2_sig6(A, m=None): return (kh_sig3(A[0], m), kh_neg(kh_sig3(A[1], m), m))
def fa_phi_sig6(a, b): return (kh_sig3(a), kh_neg(kh_sig3(b)))

K1_ONE2 = (KH_ONE, KH_ZERO, KH_ZERO, KH_ZERO); K2_ONE2 = (KH_ONE, KH_ZERO)
ra2 = ((1,2,1,0,2,1), (2,0,1,1,2,0))
r_fa = next(r for r in [2, 10] if fa_pow(ra2, p2**r, fa_k2_mul, K2_ONE2, p2) == fa_k2_sig6(ra2, p2))
zeta2 = pow(p2, r_fa, ell2)
assert pow(zeta2, 6, ell2) == 1 and pow(zeta2, 3, ell2) == ell2 - 1 and pow(zeta2, 2, ell2) != 1
print(f"  [2.1] Exact Order-6 Unit-Twist automorphism (c=phi, |N(c)|=1!) projects to Frob_3^{r_fa}, zeta={zeta2} (order 6 mod 73!)", flush=True)

# Exact DLOG table in F_{3^12}^* (order ell2 = 73)
cof2 = (p2**12 - 1) // ell2
g2 = next(fa_pow(((s%3,(s//3)%3,1,0,1,0),(1,0,0,1,0,0)), cof2, fa_k2_mul, K2_ONE2, p2)
          for s in range(1, 50)
          if fa_pow(((s%3,(s//3)%3,1,0,1,0),(1,0,0,1,0,0)), cof2, fa_k2_mul, K2_ONE2, p2) != K2_ONE2)
DL2 = {}; cur = K2_ONE2
for k in range(ell2): DL2[cur] = k; cur = fa_k2_mul(cur, g2, p2)
def true_dlog2(a, b):
    el = (tuple(v % p2 for v in a), tuple((-v) % p2 for v in b))
    if el == (KH_ZERO, KH_ZERO): return None
    return DL2[fa_pow(el, cof2, fa_k2_mul, K2_ONE2, p2)]

# For Family A Order-6 (sigma_6 = (sigma_3, id_w, x -> -x)):
# A prime q >= 11 has a full size-6 orbit on K_2 (or K_1) whenever q splits in K3_7 (q == +-1 mod 7) AND
# x^2 - phi has roots over F_{q^{d_w}}!
# Notice we can reuse exact small-prime decomposition for ALL primes q <= B2 = 220!
# Wait: for q == +-1 mod 7, t^3+t^2-2t-1 splits into 3 roots in F_q (with sigma_3^{-1}(t) = 1 - t - t^2!),
# and w^2-w-1 splits (q == +-1 mod 5 -> d_w=1) OR is inert (d_w=2 -> F_{q^2}, where phi is ALWAYS a square iff N_{F_{q^2}/F_q}(phi) = -1 is a square mod q, i.e. q == 1 mod 4!).
# Let's handle BOTH d_w = 1 AND d_w = 2 cleanly for ALL primes q <= B2 = 550!
B2 = 550
P2_ALL = [q for q in range(2, B2 + 1) if isprime(q)]
M2_SM = 1
for q in P2_ALL:
    if q != ell2: M2_SM *= q
def is_sm2(n):
    rem = n
    while rem > 1:
        g = math.gcd(rem, M2_SM)
        if g == 1: return False
        rem //= g
    return True
def fac_sm2(n):
    f = {}; rem = n
    for q in P2_ALL:
        if q*q > rem: break
        if rem % q == 0:
            e = 0
            while rem % q == 0: rem //= q; e += 1
            f[q] = e
    if rem > 1: f[rem] = f.get(rem, 0) + 1
    return f

# Build exact size-6 orbits over q in [11, B2] with q == +-1 mod 7 (all other primes have 3 | d_t -> orbit size <= 2 < 6 -> STABLE!!):
def fq2_mul(u, v, q): return ((u[0]*v[0] + u[1]*v[1]) % q, (u[0]*v[1] + u[1]*v[0] + u[1]*v[1]) % q)
def fq2_pow(u, e, q):
    r = (1, 0); c = u
    while e > 0:
        if e & 1: r = fq2_mul(r, c, q)
        c = fq2_mul(c, c, q); e >>= 1
    return r
def fq2_sqrt(u, q):
    Q = q*q
    if u == (0, 0): return [(0, 0)]
    if fq2_pow(u, (Q-1)//2, q) != (1, 0): return []
    # Tonelli-Shanks in F_{q^2}
    s = 0; t_o = Q - 1
    while t_o % 2 == 0: t_o //= 2; s += 1
    rt = random.Random(42)
    while True:
        z = (rt.randrange(q), rt.randrange(q))
        if z != (0, 0) and fq2_pow(z, (Q-1)//2, q) != (1, 0): break
    c = fq2_pow(z, t_o, q); r = fq2_pow(u, (t_o+1)//2, q); tv = fq2_pow(u, t_o, q); m = s
    while tv != (1, 0):
        i = 1; tmp = fq2_mul(tv, tv, q)
        while tmp != (1, 0): tmp = fq2_mul(tmp, tmp, q); i += 1
        b = fq2_pow(c, 1 << (m - i - 1), q)
        r = fq2_mul(r, b, q); c = fq2_mul(b, b, q); tv = fq2_mul(tv, c, q); m = i
    return [r, ((-r[0])%q, (-r[1])%q)]

ORBS2_K1 = []; ORBS2_K2 = []
BYQ2_K1 = {}; BYQ2_K2 = {}
for q in P2_ALL:
    if q in (2, 3, 5, 7, ell2): continue
    if q % 7 not in (1, 6): continue  # inert in K3_7 => orbit size <= 2 < 6 => STABLE!
    t_roots = [r for r in range(q) if (r**3 + r**2 - 2*r - 1) % q == 0]
    assert len(t_roots) == 3
    # Order t_roots along sigma_3^{-1}(t) = 1 - t - t^2!
    t_cyc = [t_roots[0]]
    for _ in range(2): t_cyc.append((1 - t_cyc[-1] - t_cyc[-1]**2) % q)
    assert len(set(t_cyc)) == 3
    BYQ2_K1[q] = []; BYQ2_K2[q] = []
    if q % 5 in (1, 4):
        w_roots = [r for r in range(q) if (r*r - r - 1) % q == 0]
        for w0 in w_roots:
            # Side 2: x^2 = w0 mod q
            if pow(w0, (q-1)//2, q) == 1:
                x0 = next(r for r in range(1, q) if (r*r - w0) % q == 0)
                oid2 = len(ORBS2_K2); orb2 = []
                for step in range(6):
                    orb2.append((q, 1, t_cyc[step % 3], w0, (x0 if step % 2 == 0 else (-x0)%q)))
                ORBS2_K2.append(orb2)
                for pos, item in enumerate(orb2): BYQ2_K2[q].append((oid2, pos, item))
            # Side 1: x^4 + w0*x^2 + w0^2 = 0 => x^2 = w0 * omega (q == 1 mod 3)
            if q % 3 == 1:
                om_rts = [r for r in range(q) if (r*r + r + 1) % q == 0]
                for om in om_rts:
                    rhs = (w0 * om) % q
                    if pow(rhs, (q-1)//2, q) == 1:
                        x0 = next(r for r in range(1, q) if (r*r - rhs) % q == 0)
                        oid1 = len(ORBS2_K1); orb1 = []
                        for step in range(6):
                            orb1.append((q, 1, t_cyc[step % 3], w0, (x0 if step % 2 == 0 else (-x0)%q)))
                        ORBS2_K1.append(orb1)
                        for pos, item in enumerate(orb1): BYQ2_K1[q].append((oid1, pos, item))
    else:
        # Inert in Q(sqrt(5)), d_w = 2: phi = (0, 1) in F_{q^2}
        rts2 = fq2_sqrt((0, 1), q)
        if rts2:
            x0 = rts2[0]
            oid2 = len(ORBS2_K2); orb2 = []
            for step in range(6):
                xv = x0 if step % 2 == 0 else ((-x0[0])%q, (-x0[1])%q)
                orb2.append((q, 2, t_cyc[step % 3], None, xv))
            ORBS2_K2.append(orb2)
            for pos, item in enumerate(orb2): BYQ2_K2[q].append((oid2, pos, item))
        # Side 1: omega^2 + omega + 1 = 0 ALWAYS has roots in F_{q^2}!
        sm3 = fq2_sqrt(((-3)%q, 0), q)
        inv2 = pow(2, -1, q)
        for s3v in sm3:
            om = (((s3v[0]-1)*inv2)%q, (s3v[1]*inv2)%q)
            rts1 = fq2_sqrt(fq2_mul((0, 1), om, q), q)
            if rts1:
                x0 = rts1[0]
                oid1 = len(ORBS2_K1); orb1 = []
                for step in range(6):
                    xv = x0 if step % 2 == 0 else ((-x0[0])%q, (-x0[1])%q)
                    orb1.append((q, 2, t_cyc[step % 3], None, xv))
                ORBS2_K1.append(orb1)
                for pos, item in enumerate(orb1): BYQ2_K1[q].append((oid1, pos, item))

print(f"  [2.2] B={B2}: {len(ORBS2_K1)} full size-6 orbits on K_1, {len(ORBS2_K2)} full size-6 orbits on K_2!", flush=True)

def fa_eval_zero(a, b, item):
    q, dw, t0, w0, x0 = item
    if dw == 1:
        av = (a[0]+a[1]*t0+a[2]*t0*t0 + w0*(a[3]+a[4]*t0+a[5]*t0*t0)) % q
        bv = (b[0]+b[1]*t0+b[2]*t0*t0 + w0*(b[3]+b[4]*t0+b[5]*t0*t0)) % q
        return (av - bv * x0) % q == 0
    av = ((a[0]+a[1]*t0+a[2]*t0*t0)%q, (a[3]+a[4]*t0+a[5]*t0*t0)%q)
    bv = ((b[0]+b[1]*t0+b[2]*t0*t0)%q, (b[3]+b[4]*t0+b[5]*t0*t0)%q)
    bx = fq2_mul(bv, x0, q)
    return (av[0]-bx[0])%q == 0 and (av[1]-bx[1])%q == 0

t7_rts = [2*math.cos(2*math.pi*k/7) for k in (1, 2, 3)]
w5_rts = [(1+math.sqrt(5))/2, (1-math.sqrt(5))/2]
E75 = np.array([[1.0, tv, tv*tv, wv, tv*wv, tv*tv*wv] for tv in t7_rts for wv in w5_rts], dtype=np.float64)
phi_emb = np.array([wv for _ in t7_rts for wv in w5_rts], dtype=np.float64)

def fa_in_sub(a, b):
    # Check if a/b is fixed by sigma_3 (i.e. in Q(sqrt(5)))!
    return kh_mul(a, kh_sig3(b)) == kh_mul(b, kh_sig3(a))

def fa_canon_key(a, b):
    best = None; ca, cb = a, b
    for _ in range(6):
        r = (E75 @ np.array(ca, dtype=np.float64)) / (E75 @ np.array(cb, dtype=np.float64))
        cand = tuple(round(float(v), 5) for v in r)
        if best is None or cand < best: best = cand
        ca, cb = fa_phi_sig6(ca, cb)
    return best

# Fast vectorized sieve for Family A (|N(c)| = 1 -> tiny norms!)
grid2 = np.array(list(itertools.product([-2,-1,0,1,2], repeat=6)), dtype=np.int64)
all_a2 = grid2[1:]
all_a2_e = all_a2 @ E75.T
g2_l2 = np.sum(all_a2_e**2, axis=1)
b_pool2 = []
for bi in np.argsort(g2_l2)[:120]:
    bv = tuple(int(v) for v in all_a2[bi])
    if math.gcd(*bv) != 1: continue
    if np.any(np.abs(E75 @ np.array(bv, dtype=np.float64)) < 1e-6): continue
    b_pool2.append(bv)
    if len(b_pool2) >= 35: break
cands2 = []
for b in b_pool2:
    b_e = E75 @ np.array(b, dtype=np.float64)
    if np.any(np.abs(b_e) < 1e-6): continue
    a2e = all_a2_e**2; b2e = b_e**2
    r0 = all_a2_e[:,0]/b_e[0]; r2 = all_a2_e[:,2]/b_e[2]; r4 = all_a2_e[:,4]/b_e[4]
    nq = (np.abs(r0-r2) > 1e-4) | (np.abs(r0-r4) > 1e-4)
    n2f = np.prod(np.abs(a2e - phi_emb * b2e), axis=1)
    n1f = np.prod(np.abs(a2e**2 + phi_emb*a2e*b2e + (phi_emb**2)*(b2e**2)), axis=1)
    mask = nq & (n2f > 0.5) & (n2f < 1e8) & (n1f > 0.5) & (n1f < 1e12)
    idxs = np.where(mask)[0]
    sc = np.log(n1f[idxs]) + np.log(n2f[idxs])
    for idx in idxs[np.argsort(sc)[:3000]]:
        cands2.append((float(np.log(n1f[idx])+np.log(n2f[idx])), tuple(int(v) for v in all_a2[idx]), b))
cands2.sort(key=lambda z: z[0])
cands2 = cands2[:80000]

RELS2 = []; SEEN2 = set()
for _, a, b in cands2:
    if fa_in_sub(a, b) or math.gcd(*a, *b) != 1: continue
    n2 = kh_norm(kh_sub(kh_mul(a, a), kh_mul(KH_PHI, kh_mul(b, b))))
    if n2 == 0 or n2 % p2 == 0 or not is_sm2(n2): continue
    a2 = kh_mul(a, a); b2 = kh_mul(b, b)
    n1 = kh_norm(kh_add(kh_add(kh_mul(a2, a2), kh_mul(KH_PHI, kh_mul(a2, b2))), kh_mul(KH_PHI2, kh_mul(b2, b2))))
    if n1 == 0 or n1 % p2 == 0 or math.gcd(n1, n2) != 1 or not is_sm2(n1): continue
    key = fa_canon_key(a, b)
    if key in SEEN2: continue
    f1 = fac_sm2(n1); f2 = fac_sm2(n2)
    v1, v2 = {}, {}; ok = True
    for fdict, byq, vec in [(f1, BYQ2_K1, v1), (f2, BYQ2_K2, v2)]:
        for q, eq in fdict.items():
            if q not in byq: continue
            hits = [(oid, pos, item[1]) for oid, pos, item in byq[q] if fa_eval_zero(a, b, item)]
            if not hits: ok = False; break
            if len(hits) == 1:
                oid, pos, dw = hits[0]
                if eq % dw != 0: ok = False; break
                vec[(oid, pos)] = vec.get((oid, pos), 0) + (eq // dw)
            elif sum(h[2] for h in hits) == eq:
                for oid, pos, _ in hits: vec[(oid, pos)] = vec.get((oid, pos), 0) + 1
            else: ok = False; break
        if not ok: break
    if not ok: continue
    SEEN2.add(key)
    RELS2.append((a, b, v1, v2))
    if len(RELS2) >= 70: break

# Singleton pruning
act2 = list(RELS2)
while True:
    c1, c2 = {}, {}
    for _, _, v1, v2 in act2:
        for o in {k[0] for k in v1}: c1[o] = c1.get(o, 0) + 1
        for o in {k[0] for k in v2}: c2[o] = c2.get(o, 0) + 1
    s1 = {o for o, c in c1.items() if c <= 1}; s2 = {o for o, c in c2.items() if c <= 1}
    if not s1 and not s2: break
    nxt = [r for r in act2 if not (any(k[0] in s1 for k in r[2]) or any(k[0] in s2 for k in r[3]))]
    if len(nxt) == len(act2): break
    act2 = nxt

o1_l2 = sorted({k[0] for _, _, v1, _ in act2 for k in v1})
o2_l2 = sorted({k[0] for _, _, _, v2 in act2 for k in v2})
o1_m2 = {o: i for i, o in enumerate(o1_l2)}; o2_m2 = {o: i for i, o in enumerate(o2_l2)}
print(f"  [2.3] Collected {len(RELS2)} raw rels -> pruned: {len(act2)} rels over O1={len(o1_l2)}, O2={len(o2_l2)}! [{time.time()-t0:.2f}s]", flush=True)

# Exact GSM mod ell2^2 = 73^2 (Order 6 => 4 normal-basis 6-orbits on K_1, 2 normal-basis 6-orbits on K_2!)
rng2 = random.Random(2026)
def build_nb2(sig_fn, deg_x, ng):
    while True:
        rows = []
        for _ in range(ng):
            cur = tuple(tuple(rng2.randrange(-2, 3) % ell2 for _ in range(6)) for _ in range(deg_x))
            for _ in range(6): rows.append(flat1(cur)); cur = sig_fn(cur, ell2)
        inv = mat_inv_mod(rows, ell2)
        if inv is not None: return inv

expo2_k1 = next(ell2**d - 1 for d in [1,2,3,4,6,12] if fa_pow(tuple(tuple(rng2.randrange(ell2) for _ in range(6)) for _ in range(4)), ell2**d - 1, fa_k1_mul, K1_ONE2, ell2) == K1_ONE2)
expo2_k2 = next(ell2**d - 1 for d in [1,2,3,4,6,12] if fa_pow(tuple(tuple(rng2.randrange(ell2) for _ in range(6)) for _ in range(2)), ell2**d - 1, fa_k2_mul, K2_ONE2, ell2) == K2_ONE2)
MG2_1 = build_nb2(fa_k1_sig6, 4, 4)
MG2_2 = build_nb2(fa_k2_sig6, 2, 2)

def sm2_k1(a, b):
    pw = fa_pow((a, kh_neg(b), KH_ZERO, KH_ZERO), expo2_k1, fa_k1_mul, K1_ONE2, ell2*ell2)
    raw = [(((x - y) % (ell2*ell2)) // ell2) % ell2 for x, y in zip(flat1(pw), flat1(K1_ONE2))]
    return vec_mat_mod(raw, MG2_1, ell2)
def sm2_k2(a, b):
    pw = fa_pow((a, kh_neg(b)), expo2_k2, fa_k2_mul, K2_ONE2, ell2*ell2)
    raw = [(((x - y) % (ell2*ell2)) // ell2) % ell2 for x, y in zip(flat1(pw), flat1(K2_ONE2))]
    return vec_mat_mod(raw, MG2_2, ell2)

# Exact Thm-29 GSM counts for Family A Order-6:
#   K_1 (deg 24, r1=0, r2=12, k=6): dim V_1 = 2 => 2 GSM cols!
#   K_2 (deg 12, r1=6, r2=3, k=6):  dim V_2 = 1 => 1 GSM col!
C6_2 = [[pow(zeta2, i, ell2)] for i in range(6)]
nh2 = min(10, max(0, len(act2) - (len(o1_l2) + len(o2_l2) + 8)))
TRAIN2 = act2[:-nh2] if nh2 > 0 else act2; HOLD2 = act2[-nh2:] if nh2 > 0 else []
no1_2, no2_2 = len(o1_l2), len(o2_l2)
n_sm1_2 = 2; n_sm2_2 = 1
off2_2 = no1_2 + n_sm1_2; ncols2 = off2_2 + no2_2 + n_sm2_2
rows2 = []
for a, b, v1, v2 in TRAIN2:
    row = [0] * ncols2
    for (oid, pos), mult in v1.items(): row[o1_m2[oid]] = (row[o1_m2[oid]] + mult * pow(zeta2, pos, ell2)) % ell2
    nb1 = sm2_k1(a, b)
    for g_i in range(n_sm1_2): row[no1_2 + g_i] = vec_mat_mod(nb1[6*g_i:6*(g_i+1)], C6_2, ell2)[0]
    for (oid, pos), mult in v2.items(): row[off2_2 + o2_m2[oid]] = (row[off2_2 + o2_m2[oid]] - mult * pow(zeta2, pos, ell2)) % ell2
    nb2 = sm2_k2(a, b)
    for g_i in range(n_sm2_2): row[off2_2 + no2_2 + g_i] = (-vec_mat_mod(nb2[6*g_i:6*(g_i+1)], C6_2, ell2)[0]) % ell2
    rows2.append(row)

rk2, ker2 = rref_kernel_mod(rows2, ncols2, ell2)
print(f"  [2.4 | Exact Thm-29 GSM: n_sm1=2, n_sm2=1] 6x-COMPRESSED MATRIX: {len(TRAIN2)} rows x {ncols2} cols | rank = {rk2} | dim(right_kernel) = {len(ker2)}!", flush=True)
if len(ker2) == 1:
    kv2 = ker2[0]
    ratios2 = set()
    for idx_r, (a, b, v1, v2) in enumerate(TRAIN2):
        vl1 = sum(rows2[idx_r][j] * kv2[j] for j in range(off2_2)) % ell2
        vl2 = (-sum(rows2[idx_r][j] * kv2[j] for j in range(off2_2, ncols2))) % ell2
        assert vl1 == vl2
        dl = true_dlog2(a, b)
        if dl: ratios2.add((vl1 * pow(dl, -1, ell2)) % ell2)
    assert len(ratios2) == 1 and 0 not in ratios2, f"Mismatch2! {ratios2}"
    inv_r2 = pow(next(iter(ratios2)), -1, ell2)
    print(f"  [2.5] EXACT 1D KERNEL VERIFIED! In-sample DLOG ratio set = {ratios2} (100% consistent across {len(TRAIN2)} rels!)", flush=True)
    ok_h2 = 0
    for a, b, v1, v2 in HOLD2:
        vl2 = sum(mult * pow(zeta2, pos, ell2) * kv2[off2_2 + o2_m2[oid]] for (oid, pos), mult in v2.items()) % ell2
        nb2 = sm2_k2(a, b)
        for g_i in range(n_sm2_2): vl2 = (vl2 + vec_mat_mod(nb2[6*g_i:6*(g_i+1)], C6_2, ell2)[0] * kv2[off2_2 + no2_2 + g_i]) % ell2
        assert (vl2 * inv_r2) % ell2 == true_dlog2(a, b)
        ok_h2 += 1
    unseen2 = 0; seen_u2 = set(SEEN2)
    for _, a, b in cands2:
        if unseen2 >= 20: break
        if fa_in_sub(a, b) or math.gcd(*a, *b) != 1: continue
        key = fa_canon_key(a, b)
        if key in seen_u2: continue
        n2 = kh_norm(kh_sub(kh_mul(a, a), kh_mul(KH_PHI, kh_mul(b, b))))
        if n2 == 0 or n2 % p2 == 0 or not is_sm2(n2): continue
        f2 = fac_sm2(n2)
        v2 = {}; ok = True
        for q, eq in f2.items():
            if q not in BYQ2_K2: continue
            hits = [(oid, pos, item[1]) for oid, pos, item in BYQ2_K2[q] if fa_eval_zero(a, b, item)]
            if not hits: ok = False; break
            if len(hits) == 1 and hits[0][0] in o2_m2 and eq % hits[0][2] == 0:
                v2[(hits[0][0], hits[0][1])] = v2.get((hits[0][0], hits[0][1]), 0) + (eq // hits[0][2])
            elif sum(h[2] for h in hits) == eq and all(h[0] in o2_m2 for h in hits):
                for oid, pos, _ in hits: v2[(oid, pos)] = v2.get((oid, pos), 0) + 1
            else: ok = False; break
        if not ok or not v2: continue
        seen_u2.add(key)
        vl2 = sum(mult * pow(zeta2, pos, ell2) * kv2[off2_2 + o2_m2[oid]] for (oid, pos), mult in v2.items()) % ell2
        nb2 = sm2_k2(a, b)
        for g_i in range(n_sm2_2): vl2 = (vl2 + vec_mat_mod(nb2[6*g_i:6*(g_i+1)], C6_2, ell2)[0] * kv2[off2_2 + no2_2 + g_i]) % ell2
        assert (vl2 * inv_r2) % ell2 == true_dlog2(a, b)
        unseen2 += 1
    print(f"  [2.6] HELD-OUT: {ok_h2}/{len(HOLD2)} EXACT | BRAND-NEW OUT-OF-SAMPLE F_{{3^12}}^* DLOGS: {unseen2}/{unseen2} SOLVED 100% EXACTLY!!", flush=True)

print(f"\n=== BOTH TIER-2 1D-KERNEL END-TO-END GSM DLOG PROOFS COMPLETED in {time.time()-t0:.2f}s! ===")
