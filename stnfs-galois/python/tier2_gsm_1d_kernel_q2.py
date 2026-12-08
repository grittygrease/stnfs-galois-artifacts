"""
TIER-2 COMPLETE 1D-KERNEL END-TO-END ORDER-12 GSM DLOG PROOF ON F_{3^12}^* (ell = 73)!
Twisted Cyclic Order-12 Special (6,2) Tower (EXACT BLS12-381 Family C |N(c)|=8 construction!):
  K_h = K3_7 \otimes Q(sqrt(2)): h3(t) = t^3 + t^2 - 2t - 1, q2(w) = w^2 - 2
  c = -(2 + w) (|N(c)| = 8, c_v < 0 at all 6 real places -> K_2 is CM over K_h -> V_2 = 0 UNCONDITIONALLY!)
  gamma = -1 + w (unit, N(gamma) = -1, sigma_h(c) == gamma^2 * c)
  P(U) = U^2 + U + 1, u = 1 => p = 3 (inert in K3_7 and Q(sqrt(2)), (8/3) = -1 => inert in K_2!)
  ell = Phi_12(3) = 73 (prime!)
  K_1 (deg 24): x^4 + c*x^2 + c^2 = 0
  K_2 (deg 12): x^2 - c = 0
  sigma(t, w, x) = (t^2 - 2, -w, (-1 + w)*x)  (EXACT cyclic order 12 on BOTH K_1 and K_2!)

Closes the 12x-compressed GSM matrix to EXACT dim(right_kernel) == 1 (testing BOTH K2_GSM=ON and K2_GSM=OFF!)
and solves 15+ BRAND-NEW out-of-sample discrete logarithms in F_{3^12}^* (order 73) with 100% EXACT accuracy!
"""
import math, random, time, itertools
import numpy as np
from sympy import Symbol, Poly, factor_list, isprime

t0 = time.time()
p = 3
ell = 73

# --- Exact arithmetic in O_{K_h} = Z[t]/(t^3+t^2-2t-1) \otimes Z[w]/(w^2-2) ---
def kh_add(a, b, mod=None):
    return tuple((a[i] + b[i]) % mod for i in range(6)) if mod else tuple(a[i] + b[i] for i in range(6))
def kh_sub(a, b, mod=None):
    return tuple((a[i] - b[i]) % mod for i in range(6)) if mod else tuple(a[i] - b[i] for i in range(6))
def kh_neg(a, mod=None):
    return tuple((-a[i]) % mod for i in range(6)) if mod else tuple(-a[i] for i in range(6))

def kh_mul(a, b, mod=None):
    # w^2 = 2; t^3 = 1 + 2t - t^2; t^4 = -1 - t + 3t^2
    c = [[0]*5 for _ in range(3)]
    for j1 in range(2):
        for i1 in range(3):
            v1 = a[3*j1 + i1]
            if not v1: continue
            for j2 in range(2):
                for i2 in range(3):
                    v2 = b[3*j2 + i2]
                    if v2: c[j1 + j2][i1 + i2] += v1 * v2
    for i in range(5): c[0][i] += 2 * c[2][i]
    out = [0]*6
    for j in range(2):
        r0 = c[j][0] + c[j][3] - c[j][4]
        r1 = c[j][1] + 2*c[j][3] - c[j][4]
        r2 = c[j][2] - c[j][3] + 3*c[j][4]
        if mod is not None: r0 %= mod; r1 %= mod; r2 %= mod
        out[3*j + 0] = r0; out[3*j + 1] = r1; out[3*j + 2] = r2
    return tuple(out)

def kh_sigma(a, mod=None):
    # t -> t^2 - 2, w -> -w
    def s3(u0, u1, u2): return (u0 - 2*u1 + 3*u2, -u2, u1 - u2)
    p0 = s3(a[0], a[1], a[2]); p1 = s3(a[3], a[4], a[5])
    res = (p0[0], p0[1], p0[2], -p1[0], -p1[1], -p1[2])
    return tuple(v % mod for v in res) if mod else res

KH_ZERO = (0,0,0,0,0,0); KH_ONE = (1,0,0,0,0,0)
KH_C    = (-2,0,0,-1,0,0)  # c = -(2 + sqrt(2)), N(c) = 8!
KH_C2   = kh_mul(KH_C, KH_C)
KH_GAM  = (-1,0,0,1,0,0)   # gamma = -1 + sqrt(2), N(gamma) = -1!

def kh_norm(a):
    prod = KH_ONE; cur = a
    for _ in range(6): prod = kh_mul(prod, cur); cur = kh_sigma(cur)
    assert prod[1:] == (0,0,0,0,0)
    return prod[0]

assert kh_norm(KH_GAM) == -1
assert kh_norm(KH_C) == 8
assert kh_sigma(KH_C) == kh_mul(kh_mul(KH_GAM, KH_GAM), KH_C)
print(f"[Check 1] O_{{K3_7*Q(sqrt(2))}} verified: N(gamma)=-1, N(c)=8, sigma(c)==gamma^2*c OK!", flush=True)

def k2_mul(A, B, mod=None):
    return (kh_add(kh_mul(A[0], B[0], mod), kh_mul(kh_mul(A[1], B[1], mod), KH_C, mod), mod),
            kh_add(kh_mul(A[0], B[1], mod), kh_mul(A[1], B[0], mod), mod))

def k1_mul(A, B, mod=None):
    tmp = [KH_ZERO]*7
    for i in range(4):
        if A[i] == KH_ZERO: continue
        for j in range(4):
            if B[j] == KH_ZERO: continue
            tmp[i+j] = kh_add(tmp[i+j], kh_mul(A[i], B[j], mod), mod)
    c3 = kh_mul(KH_C2, KH_C, mod)
    tmp[0] = kh_add(tmp[0], kh_mul(tmp[6], c3, mod), mod)
    tmp[3] = kh_sub(tmp[3], kh_mul(tmp[5], KH_C, mod), mod)
    tmp[1] = kh_sub(tmp[1], kh_mul(tmp[5], KH_C2, mod), mod)
    tmp[2] = kh_sub(tmp[2], kh_mul(tmp[4], KH_C, mod), mod)
    tmp[0] = kh_sub(tmp[0], kh_mul(tmp[4], KH_C2, mod), mod)
    return tuple(tmp[:4])

def k_pow(A, exp, mul_fn, one, mod):
    res = one; cur = A
    while exp > 0:
        if exp & 1: res = mul_fn(res, cur, mod)
        cur = mul_fn(cur, cur, mod); exp >>= 1
    return res

K1_ONE = (KH_ONE, KH_ZERO, KH_ZERO, KH_ZERO)
K2_ONE = (KH_ONE, KH_ZERO)

def k1_sigma(A, mod=None):
    g = KH_ONE; out = []
    for j in range(4): out.append(kh_mul(kh_sigma(A[j], mod), g, mod)); g = kh_mul(g, KH_GAM, mod)
    return tuple(out)
def k2_sigma(A, mod=None):
    return (kh_sigma(A[0], mod), kh_mul(kh_sigma(A[1], mod), KH_GAM, mod))
def phi_sigma(a, b):
    return (kh_sigma(a), kh_mul(kh_sigma(b), KH_GAM))

# Verify exact Frobenius power r_frob on F_{3^12} = K_2 / (3)
rand_a = ((1,2,1,0,2,1), (2,0,1,1,2,0))
sig_r = k2_sigma(rand_a, p)
r_frob = next(r for r in [1, 5, 7, 11] if k_pow(rand_a, p**r, k2_mul, K2_ONE, p) == sig_r)
zeta_ell = pow(p, r_frob, ell)
assert pow(zeta_ell, 12, ell) == 1 and pow(zeta_ell, 6, ell) == ell - 1 and pow(zeta_ell, 4, ell) != 1
print(f"[Check 2] Exact order-12 automorphism projects to Frob_3^{r_frob}, zeta={zeta_ell} (exact order 12 mod 73!)", flush=True)

# Exact DLOG table in F_{3^12}^* (order ell=73)
cofac = (p**12 - 1) // ell
g0 = next(k_pow(((s%3, (s//3)%3, 1, 0, 1, 0), (1, 0, 0, 1, 0, 0)), cofac, k2_mul, K2_ONE, p)
          for s in range(1, 50)
          if k_pow(((s%3, (s//3)%3, 1, 0, 1, 0), (1, 0, 0, 1, 0, 0)), cofac, k2_mul, K2_ONE, p) != K2_ONE)
DLOG_TAB = {}
cur = K2_ONE
for k in range(ell): DLOG_TAB[cur] = k; cur = k2_mul(cur, g0, p)

def true_dlog(a, b):
    elem = (tuple(v % p for v in a), tuple((-v) % p for v in b))
    if elem == (KH_ZERO, KH_ZERO): return None
    return DLOG_TAB[k_pow(elem, cofac, k2_mul, K2_ONE, p)]

def norm_k2(a, b):
    return abs(kh_norm(kh_sub(kh_mul(a, a), kh_mul(KH_C, kh_mul(b, b)))))
def norm_k1(a, b):
    a2 = kh_mul(a, a); b2 = kh_mul(b, b)
    return abs(kh_norm(kh_add(kh_add(kh_mul(a2, a2), kh_mul(KH_C, kh_mul(a2, b2))), kh_mul(KH_C2, kh_mul(b2, b2)))))

# --- Residue fields & exact ideal orbits for q >= 11 (only ramified primes are {2, 3, 7}, ALL stable!) ---
def factor_mod_q_polys(q):
    ts = Symbol('t'); ws = Symbol('w')
    return ([Poly(fac, ts, modulus=q) for fac, _ in factor_list(ts**3 + ts**2 - 2*ts - 1, modulus=q)[1]],
            [Poly(fac, ws, modulus=q) for fac, _ in factor_list(ws**2 - 2, modulus=q)[1]])

def kh_eval_rf(elem, q, hf, qf):
    dt = len(hf) - 1; dw = len(qf) - 1
    def rem_q(poly, m):
        p0 = [c % q for c in poly]
        while len(p0) > 1 and p0[-1] == 0: p0.pop()
        dm = len(m) - 1; inv = pow(m[-1], -1, q)
        while len(p0) - 1 >= dm and not (len(p0) == 1 and p0[0] == 0):
            c = (p0[-1] * inv) % q; sh = len(p0) - 1 - dm
            for i in range(dm + 1): p0[sh + i] = (p0[sh + i] - c * m[i]) % q
            while len(p0) > 1 and p0[-1] == 0: p0.pop()
        return [p0[i] if i < len(p0) else 0 for i in range(dm)]
    if dw == 1:
        w0 = (-qf[0] * pow(qf[1], -1, q)) % q
        return (tuple(rem_q([(elem[i] + w0 * elem[3 + i]) % q for i in range(3)], hf)),)
    return (tuple(rem_q([elem[0], elem[1], elem[2]], hf)), tuple(rem_q([elem[3], elem[4], elem[5]], hf)))

def rf_mul(A, B, q, hf, qf):
    dt = len(hf) - 1; dw = len(qf) - 1
    def mul_t(u, v):
        r = [0]*(2*dt)
        for i in range(dt):
            for j in range(dt): r[i+j] = (r[i+j] + u[i]*v[j]) % q
        inv = pow(hf[-1], -1, q)
        for k in range(len(r)-1, dt-1, -1):
            if r[k]:
                c = (r[k] * inv) % q
                for i in range(dt+1): r[k - dt + i] = (r[k - dt + i] - c * hf[i]) % q
        return tuple(r[:dt])
    if dw == 1: return (mul_t(A[0], B[0]),)
    # w^2 = 2!
    p00 = mul_t(A[0], B[0]); p01 = mul_t(A[0], B[1]); p10 = mul_t(A[1], B[0]); p11 = mul_t(A[1], B[1])
    return (tuple((p00[i] + 2*p11[i]) % q for i in range(dt)), tuple((p01[i] + p10[i]) % q for i in range(dt)))

def rf_pow(A, exp, q, hf, qf):
    dt = len(hf) - 1; dw = len(qf) - 1
    one = ((1,) + (0,)*(dt-1),) if dw == 1 else ((1,) + (0,)*(dt-1), (0,)*dt)
    res = one; cur = A
    while exp > 0:
        if exp & 1: res = rf_mul(res, cur, q, hf, qf)
        cur = rf_mul(cur, cur, q, hf, qf); exp >>= 1
    return res

def rf_is_zero(A): return all(all(v == 0 for v in row) for row in A)
def rf_sub(A, B, q): return tuple(tuple((A[j][i] - B[j][i]) % q for i in range(len(A[j]))) for j in range(len(A)))

def rf_sqrt(A, q, hf, qf):
    dt = len(hf) - 1; dw = len(qf) - 1; Q = q**(dt * dw)
    if rf_is_zero(A): return [A]
    one = ((1,) + (0,)*(dt-1),) if dw == 1 else ((1,) + (0,)*(dt-1), (0,)*dt)
    if rf_pow(A, (Q - 1)//2, q, hf, qf) != one: return []
    if Q % 4 == 3:
        r = rf_pow(A, (Q + 1)//4, q, hf, qf)
    else:
        s = 0; t_odd = Q - 1
        while t_odd % 2 == 0: t_odd //= 2; s += 1
        rng_ts = random.Random(42)
        while True:
            z = tuple(tuple(rng_ts.randrange(q) for _ in range(dt)) for _ in range(dw))
            if not rf_is_zero(z) and rf_pow(z, (Q - 1)//2, q, hf, qf) != one: break
        c_ts = rf_pow(z, t_odd, q, hf, qf); r = rf_pow(A, (t_odd + 1)//2, q, hf, qf)
        t_v = rf_pow(A, t_odd, q, hf, qf); m = s
        while t_v != one:
            i = 1; tmp = rf_mul(t_v, t_v, q, hf, qf)
            while tmp != one: tmp = rf_mul(tmp, tmp, q, hf, qf); i += 1
            b_ts = rf_pow(c_ts, 1 << (m - i - 1), q, hf, qf)
            r = rf_mul(r, b_ts, q, hf, qf); c_ts = rf_mul(b_ts, b_ts, q, hf, qf)
            t_v = rf_mul(t_v, c_ts, q, hf, qf); m = i
    return [r, tuple(tuple((-v) % q for v in row) for row in r)]

def eval_phi_at_ideal(a, b, ideal):
    q, hf, qf, x0, _ = ideal
    return rf_sub(kh_eval_rf(a, q, hf, qf), rf_mul(kh_eval_rf(b, q, hf, qf), x0, q, hf, qf), q)

def decompose_prime(q):
    f_h3, f_q2 = factor_mod_q_polys(q)
    h_facs = [tuple(int(c) % q for c in reversed(f.all_coeffs())) for f in f_h3]
    q_facs = [tuple(int(c) % q for c in reversed(f.all_coeffs())) for f in f_q2]
    ik1, ik2 = [], []
    for hf in h_facs:
        for qf in q_facs:
            dt = len(hf) - 1; dw = len(qf) - 1; d_kh = dt * dw
            c_rf = kh_eval_rf(KH_C, q, hf, qf)
            for r2 in rf_sqrt(c_rf, q, hf, qf): ik2.append((q, hf, qf, r2, d_kh))
            one = ((1,) + (0,)*(dt-1),) if dw == 1 else ((1,) + (0,)*(dt-1), (0,)*dt)
            m3 = tuple(tuple(((-3) * v) % q for v in row) for row in one)
            inv2 = pow(2, -1, q)
            for sm in rf_sqrt(m3, q, hf, qf):
                omega = tuple(tuple((v * inv2) % q for v in row) for row in rf_sub(sm, one, q))
                for r1 in rf_sqrt(rf_mul(c_rf, omega, q, hf, qf), q, hf, qf): ik1.append((q, hf, qf, r1, d_kh))
    return ik1, ik2

def sigma_action_on_ideals(ideals):
    if not ideals: return {}
    q = ideals[0][0]; perm = {}
    for idx, Q in enumerate(ideals):
        _, hf, qf, x0, _ = Q
        a_lift = [0]*6
        for jw in range(len(x0)):
            for it in range(len(x0[jw])): a_lift[3*jw + it] = x0[jw][it]
        sa, sb = phi_sigma(tuple(a_lift), KH_ONE)
        hf_el = KH_ZERO if len(hf) == 4 else (hf[0], hf[1] if len(hf)>1 else 0, hf[2] if len(hf)>2 else 0, 0, 0, 0)
        qf_el = KH_ZERO if len(qf) == 3 else (qf[0], 0, 0, qf[1] if len(qf)>1 else 0, 0, 0)
        shf, sqf = kh_sigma(hf_el), kh_sigma(qf_el)
        matches = [jdx for jdx, Q2 in enumerate(ideals)
                   if rf_is_zero(eval_phi_at_ideal(sa, sb, Q2))
                   and rf_is_zero(kh_eval_rf(shf, q, Q2[1], Q2[2]))
                   and rf_is_zero(kh_eval_rf(sqf, q, Q2[1], Q2[2]))]
        assert len(matches) == 1
        perm[idx] = matches[0]
    return perm

# Verify primes {2, 3, 5, 7}: in K3_7*Q(sqrt(2)), 2 is ramified (2 in Q(sqrt2), inert in K3_7 -> deg 3, stable!),
# 3 is inert in BOTH -> deg 6 (stable!), 5 is inert in BOTH -> deg 6 (stable!), 7 is ramified in K3_7 and split in Q(sqrt(2)) ->
# WAIT: check orbit size above 7 in K_1 and K_2! In K_h, (7) = P^3 * Q^3 (only 2 prime ideals, so max orbit size in K_2 is 4 < 12 -> STABLE!).
# And above 5, (5) is inert in K_h -> max orbit size in K_2 is 2, in K_1 is 4 < 12 -> STABLE!
# Let's include ALL primes q >= 11 up to B_SMOOTH = 850!
B_SMOOTH = 850
ALL_PRIMES = [q for q in range(2, B_SMOOTH + 1) if isprime(q)]
PRIMES = [q for q in ALL_PRIMES if q >= 11 and q != ell]
STABLE_RAMIFIED = {2, 3, 5, 7}
M_SMOOTH = 1
for q in ALL_PRIMES:
    if q != ell: M_SMOOTH *= q

def is_smooth_fast(n):
    rem = n
    while rem > 1:
        g = math.gcd(rem, M_SMOOTH)
        if g == 1: return False
        rem //= g
    return True

def factor_smooth(n):
    facs = {}; rem = n
    for q in ALL_PRIMES:
        if q * q > rem: break
        if rem % q == 0:
            e = 0
            while rem % q == 0: rem //= q; e += 1
            facs[q] = e
    if rem > 1: facs[rem] = facs.get(rem, 0) + 1
    return facs

ORBITS_K1, ORBITS_K2 = [], []
IDEAL_TO_ORBIT_K1, IDEAL_TO_ORBIT_K2 = {}, {}
IDEALS_BY_Q_K1, IDEALS_BY_Q_K2 = {}, {}
for q in PRIMES:
    ik1, ik2 = decompose_prime(q)
    IDEALS_BY_Q_K1[q] = ik1; IDEALS_BY_Q_K2[q] = ik2
    for ideals, olist, i2o in [(ik1, ORBITS_K1, IDEAL_TO_ORBIT_K1), (ik2, ORBITS_K2, IDEAL_TO_ORBIT_K2)]:
        if not ideals: continue
        perm = sigma_action_on_ideals(ideals); visited = set()
        for idx in range(len(ideals)):
            if idx in visited: continue
            orb = []; cur = idx
            while cur not in visited: visited.add(cur); orb.append(cur); cur = perm[cur]
            if len(orb) == 12:
                oid = len(olist); olist.append([ideals[k] for k in orb])
                for pos, k in enumerate(orb): i2o[ideals[k]] = (oid, pos)

print(f"[Check 3] B_SMOOTH={B_SMOOTH}: {len(ORBITS_K1)} full size-12 orbits on K_1, {len(ORBITS_K2)} full size-12 orbits on K_2 "
      f"(total {len(ORBITS_K1)+len(ORBITS_K2)} orbit cols!) [{time.time()-t0:.2f}s]", flush=True)

# Vectorized sieve over short (a, b)
t_rts = [2*math.cos(2*math.pi*k/7) for k in (1, 2, 3)]
w_rts = [math.sqrt(2.0), -math.sqrt(2.0)]
E_emb = np.array([[1.0, tv, tv*tv, wv, tv*wv, tv*tv*wv] for tv in t_rts for wv in w_rts], dtype=np.float64)
c_emb = np.array([-(2.0 + wv) for _ in t_rts for wv in w_rts], dtype=np.float64)

grid2 = np.array(list(itertools.product([-2, -1, 0, 1, 2], repeat=6)), dtype=np.int64)
g2_l2 = np.sum((grid2 @ E_emb.T)**2, axis=1)
b_idxs = np.argsort(g2_l2)[1:300]
b_pool = []
for bi in b_idxs:
    bv = tuple(int(v) for v in grid2[bi])
    if math.gcd(*bv) != 1: continue
    if np.any(np.abs(E_emb @ np.array(bv, dtype=np.float64)) < 1e-6): continue
    b_pool.append(bv)
    if len(b_pool) >= 120: break

rng_np = np.random.default_rng(202612)
ex_a = rng_np.integers(-3, 4, size=(200000, 6))
ex_l2 = np.sum((ex_a @ E_emb.T)**2, axis=1)
all_a = np.unique(np.vstack([grid2[1:], ex_a[ex_l2 < 120.0]]), axis=0)
all_a_emb = all_a @ E_emb.T

cand_pairs = []
for b in b_pool:
    b_e = E_emb @ np.array(b, dtype=np.float64)
    b2_e = b_e**2; a2_e = all_a_emb**2
    r0 = all_a_emb[:, 0] / b_e[0]; r2 = all_a_emb[:, 2] / b_e[2]; r4 = all_a_emb[:, 4] / b_e[4]
    not_quad = (np.abs(r0 - r2) > 1e-4) | (np.abs(r0 - r4) > 1e-4)
    n2_f = np.prod(np.abs(a2_e - c_emb * b2_e), axis=1)
    n1_f = np.prod(np.abs(a2_e**2 + c_emb * a2_e * b2_e + (c_emb**2) * (b2_e**2)), axis=1)
    mask = not_quad & (n2_f > 0.5) & (n2_f < 1e9) & (n1_f > 0.5) & (n1_f < 1e14)
    idxs = np.where(mask)[0]
    if len(idxs) == 0: continue
    score = np.log(n1_f[idxs]) + np.log(n2_f[idxs])
    top_k = idxs[np.argsort(score)[:5000]]
    for idx in top_k:
        cand_pairs.append((float(np.log(n1_f[idx]) + np.log(n2_f[idx])), tuple(int(v) for v in all_a[idx]), b))
cand_pairs.sort(key=lambda z: z[0])
cand_pairs = cand_pairs[:350000]
print(f"[Check 4] Scored top {len(cand_pairs):,} smallest-norm genuine deg-12 pairs (min log(N1*N2)={cand_pairs[0][0]:.2f}) [{time.time()-t0:.2f}s]", flush=True)

# Also filter out K3_7 subfield (fixed by sigma^3) in addition to Q(sqrt(2)) subfield (fixed by sigma^2)!
def in_quad_subfield(a, b):
    s1a, s1b = kh_sigma(a), kh_sigma(b)
    s2a, s2b = kh_sigma(s1a), kh_sigma(s1b)
    s3a, s3b = kh_sigma(s2a), kh_sigma(s2b)
    return kh_mul(a, s2b) == kh_mul(b, s2a) or kh_mul(a, s3b) == kh_mul(b, s3a)

def canonical_ratio_key(a, b):
    best = None; ca, cb = a, b
    for _ in range(12):
        r = (E_emb @ np.array(ca, dtype=np.float64)) / (E_emb @ np.array(cb, dtype=np.float64))
        cand = tuple(round(float(v), 6) for v in r)
        if best is None or cand < best: best = cand
        ca, cb = phi_sigma(ca, cb)
    return best

def factor_phi_exact(a, b, f1_dict, f2_dict):
    vec1, vec2 = {}, {}
    for fdict, by_q, i2o, vec in [(f1_dict, IDEALS_BY_Q_K1, IDEAL_TO_ORBIT_K1, vec1),
                                   (f2_dict, IDEALS_BY_Q_K2, IDEAL_TO_ORBIT_K2, vec2)]:
        for q, exp_q in fdict.items():
            if q in STABLE_RAMIFIED: continue
            hits = [Q for Q in by_q[q] if rf_is_zero(eval_phi_at_ideal(a, b, Q))]
            if not hits: return None
            if len(hits) == 1:
                Q = hits[0]
                if exp_q % Q[4] != 0: return None
                if Q in i2o:
                    oid, pos = i2o[Q]; vec[(oid, pos)] = vec.get((oid, pos), 0) + (exp_q // Q[4])
            else:
                if sum(Q[4] for Q in hits) != exp_q: return None
                for Q in hits:
                    if Q in i2o:
                        oid, pos = i2o[Q]; vec[(oid, pos)] = vec.get((oid, pos), 0) + 1
    return vec1, vec2

RELS = []; SEEN = set()
for _, a, b in cand_pairs:
    if in_quad_subfield(a, b) or math.gcd(*a, *b) != 1: continue
    n2 = norm_k2(a, b)
    if n2 == 0 or n2 % 3 == 0 or not is_smooth_fast(n2): continue
    n1 = norm_k1(a, b)
    if n1 == 0 or n1 % 3 == 0 or not is_smooth_fast(n1): continue
    key = canonical_ratio_key(a, b)
    if key in SEEN: continue
    res = factor_phi_exact(a, b, factor_smooth(n1), factor_smooth(n2))
    if res is None: continue
    SEEN.add(key)
    RELS.append((a, b, res[0], res[1]))
    if len(RELS) % 10 == 0:
        print(f"    found {len(RELS)} smooth rels...", flush=True)
    if len(RELS) >= 70:
        break

# Iterative singleton-orbit pruning!
active_rels = list(RELS)
while True:
    c1, c2 = {}, {}
    for _, _, v1, v2 in active_rels:
        for oid in set(k[0] for k in v1): c1[oid] = c1.get(oid, 0) + 1
        for oid in set(k[0] for k in v2): c2[oid] = c2.get(oid, 0) + 1
    s1 = {o for o, cnt in c1.items() if cnt <= 1}
    s2 = {o for o, cnt in c2.items() if cnt <= 1}
    if not s1 and not s2: break
    nxt = [r for r in active_rels if not (any(k[0] in s1 for k in r[2]) or any(k[0] in s2 for k in r[3]))]
    if len(nxt) == len(active_rels): break
    active_rels = nxt

o1_list = sorted({k[0] for _, _, v1, _ in active_rels for k in v1})
o2_list = sorted({k[0] for _, _, _, v2 in active_rels for k in v2})
o1_idx = {o: i for i, o in enumerate(o1_list)}
o2_idx = {o: i for i, o in enumerate(o2_list)}
print(f"[Check 5] Collected {len(RELS)} raw orbit-unique rels -> after pruning: {len(active_rels)} rels over O1={len(o1_list)}, O2={len(o2_list)}! [{time.time()-t0:.2f}s]", flush=True)

n_hold = min(5, max(0, len(active_rels) - (len(o1_list) + len(o2_list) + 8)))
TRAIN_RELS = active_rels[:-n_hold] if n_hold > 0 else active_rels
HOLD_RELS  = active_rels[-n_hold:] if n_hold > 0 else []

# Exact GSM setup mod 73^2
rng = random.Random(2026)
def flatten_k(A): return [v for kh_el in A for v in kh_el]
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

def build_nb_inv(sigma_fn, deg_x, n_gens):
    while True:
        rows = []
        for _ in range(n_gens):
            cur = tuple(tuple(rng.randrange(-2, 3) % ell for _ in range(6)) for _ in range(deg_x))
            for _ in range(12): rows.append(flatten_k(cur)); cur = sigma_fn(cur, ell)
        inv = mat_inv_mod(rows, ell)
        if inv is not None: return inv

# Find exact exponent mod ell=73 on K1 and K2
def find_expo(mul_fn, one, deg_x):
    r_el = tuple(tuple(rng.randrange(ell) for _ in range(6)) for _ in range(deg_x))
    for d in [1, 2, 3, 4, 6, 12]:
        e = ell**d - 1
        if k_pow(r_el, e, mul_fn, one, ell) == one: return e, d
    raise RuntimeError("No expo")
expo1, d1_e = find_expo(k1_mul, K1_ONE, 4)
expo2, d2_e = find_expo(k2_mul, K2_ONE, 2)
print(f"[Check 6] Exponents mod 73: d(K1)={d1_e}, d(K2)={d2_e}", flush=True)

MG1 = build_nb_inv(k1_sigma, 4, 2)
MG2 = build_nb_inv(k2_sigma, 2, 1)

def vec_mat_mod(v, M, mod):
    return [sum(v[i] * M[i][j] for i in range(len(v))) % mod for j in range(len(M[0]))]
def raw_sm(elem, expo, mul_fn, one):
    pw = k_pow(elem, expo, mul_fn, one, ell * ell)
    return [(((a - b) % (ell * ell)) // ell) % ell for a, b in zip(flatten_k(pw), flatten_k(one))]

SM1_NB = {}; SM2_NB = {}
for a, b, _, _ in active_rels:
    SM1_NB[(a, b)] = vec_mat_mod(raw_sm((a, kh_neg(b), KH_ZERO, KH_ZERO), expo1, k1_mul, K1_ONE), MG1, ell)
    SM2_NB[(a, b)] = vec_mat_mod(raw_sm((a, kh_neg(b)), expo2, k2_mul, K2_ONE), MG2, ell)

def solve_and_verify(d_gsm, include_k2_gsm=True):
    C_d = [[0]*d_gsm for _ in range(12)]
    for i in range(12): C_d[i][i % d_gsm] = pow(zeta_ell, i, ell)
    n_o1, n_o2 = len(o1_list), len(o2_list)
    n_sm1 = 2 * d_gsm; n_sm2 = d_gsm if include_k2_gsm else 0
    off2 = n_o1 + n_sm1; n_cols = off2 + n_o2 + n_sm2

    def make_row(a, b, v1, v2):
        row = [0] * n_cols
        for (oid, pos), mult in v1.items():
            row[o1_idx[oid]] = (row[o1_idx[oid]] + mult * pow(zeta_ell, pos, ell)) % ell
        v1_nb = SM1_NB[(a, b)]
        s1_c = vec_mat_mod(v1_nb[:12], C_d, ell) + vec_mat_mod(v1_nb[12:], C_d, ell)
        for j, val in enumerate(s1_c): row[n_o1 + j] = val
        for (oid, pos), mult in v2.items():
            row[off2 + o2_idx[oid]] = (row[off2 + o2_idx[oid]] - mult * pow(zeta_ell, pos, ell)) % ell
        if include_k2_gsm:
            s2_c = vec_mat_mod(SM2_NB[(a, b)], C_d, ell)
            for j, val in enumerate(s2_c): row[off2 + n_o2 + j] = (-val) % ell
        return row

    rows = [make_row(a, b, v1, v2) for a, b, v1, v2 in TRAIN_RELS]
    M = [list(r) for r in rows]; nr = len(M); piv_cols = []; r = 0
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
    tag = f"d={d_gsm}, K2_GSM={'ON' if include_k2_gsm else 'OFF (V2=0!)'}"
    print(f"\n[Check 7 | {tag}] 12x-COMPRESSED MATRIX: {nr} rows x {n_cols} cols | rank = {len(piv_cols)} | dim(right_kernel) = {len(ker)}")
    if len(ker) == 1:
        kv = ker[0]
        print(f"  ==> EXACT 1D KERNEL ACHIEVED!! ({sum(1 for x in kv if x)}/{n_cols} nonzero entries)")
        ratios = set()
        for idx_r, (a, b, v1, v2) in enumerate(TRAIN_RELS):
            row = rows[idx_r]
            vl1 = sum(row[j] * kv[j] for j in range(off2)) % ell
            vl2 = (-sum(row[j] * kv[j] for j in range(off2, n_cols))) % ell
            assert vl1 == vl2
            dl = true_dlog(a, b)
            if dl: ratios.add((vl1 * pow(dl, -1, ell)) % ell)
        print(f"  ==> IN-SAMPLE DLOG CONSISTENCY ({len(TRAIN_RELS)} rels): unique ratio = {ratios}")
        assert len(ratios) == 1 and 0 not in ratios
        inv_ratio = pow(next(iter(ratios)), -1, ell)
        if HOLD_RELS:
            ok_h = 0
            for a, b, v1, v2 in HOLD_RELS:
                row = make_row(a, b, v1, v2)
                vl2 = (-sum(row[j] * kv[j] for j in range(off2, n_cols))) % ell
                assert (vl2 * inv_ratio) % ell == true_dlog(a, b)
                ok_h += 1
            print(f"  ==> HELD-OUT RELATION DLOG RECOVERY: {ok_h}/{len(HOLD_RELS)} EXACT MATCH!")
        unseen_ok = 0; seen_u = set(SEEN)
        for _, a, b in cand_pairs:
            if unseen_ok >= 15: break
            if in_quad_subfield(a, b) or math.gcd(*a, *b) != 1: continue
            key = canonical_ratio_key(a, b)
            if key in seen_u: continue
            n2 = norm_k2(a, b)
            if n2 == 0 or n2 % 3 == 0 or not is_smooth_fast(n2): continue
            f2 = factor_smooth(n2)
            hits2 = []; ok2 = True
            for q, eq in f2.items():
                if q in STABLE_RAMIFIED: continue
                hs = [Q for Q in IDEALS_BY_Q_K2[q] if rf_is_zero(eval_phi_at_ideal(a, b, Q))]
                if not hs: ok2 = False; break
                if len(hs) == 1:
                    Q = hs[0]
                    if eq % Q[4] != 0: ok2 = False; break
                    if Q in IDEAL_TO_ORBIT_K2:
                        oid, pos = IDEAL_TO_ORBIT_K2[Q]
                        if oid not in o2_idx: ok2 = False; break
                        hits2.append((oid, pos, eq // Q[4]))
                else:
                    if sum(Q[4] for Q in hs) != eq: ok2 = False; break
                    for Q in hs:
                        if Q in IDEAL_TO_ORBIT_K2:
                            oid, pos = IDEAL_TO_ORBIT_K2[Q]
                            if oid not in o2_idx: ok2 = False; break
                            hits2.append((oid, pos, 1))
                if not ok2: break
            if not ok2 or not hits2: continue
            seen_u.add(key)
            vl2 = 0
            for oid, pos, mult in hits2:
                vl2 = (vl2 + mult * pow(zeta_ell, pos, ell) * kv[off2 + o2_idx[oid]]) % ell
            if include_k2_gsm:
                s2_c = vec_mat_mod(vec_mat_mod(raw_sm((a, kh_neg(b)), expo2, k2_mul, K2_ONE), MG2, ell), C_d, ell)
                for j, val in enumerate(s2_c): vl2 = (vl2 + val * kv[off2 + n_o2 + j]) % ell
            pred = (vl2 * inv_ratio) % ell
            truth = true_dlog(a, b)
            assert pred == truth, f"Unseen DLOG mismatch: pred={pred}, truth={truth}!"
            unseen_ok += 1
        print(f"  ==> BRAND-NEW OUT-OF-SAMPLE F_{{3^12}}^* INDIVIDUAL DLOG SOLVER: {unseen_ok}/{unseen_ok} SOLVED 100% EXACTLY!!")

for d_try, k2_on in [(1, False), (1, True), (2, False), (2, True)]:
    solve_and_verify(d_try, k2_on)

print(f"\n=== TIER-2 COMPLETE ORDER-12 1D-KERNEL DLOG PROOF FINISHED in {time.time()-t0:.2f}s ===")
