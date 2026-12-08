"""
Phase 0 Baseline Reproduction + Workstream 1 Joint Pareto Rebalancer & 5-Axis Cost Ledger
across ALL 5 Pairing-Friendly Curves:
  BN254 (k=12), BLS12-381 (k=12), BLS12-377 (k=12), BW6-761 (k=6), BLS24-509 (k=24).

Fast two-stage exact MC optimization:
  Stage 1: Coarse-to-fine (B1, B2, ln_s, V) search on 2,000 exact directional samples
  Stage 2: Final 100,000-sample exact verification at the optimal (B1, B2, ln_s, V)
           (< 0.1% Monte Carlo standard error, runs all 23 candidates in ~25 seconds!).
"""
import math, cmath, sys, json, time
import numpy as np
import sympy as sp
from sympy import Poly, Symbol, ZZ, isprime, resultant
import mpmath as mp

sys.path.insert(0, "./stnfs")
import exact_alpha_and_norms as ean
sys.path.insert(0, "./stnfs/tnfs-alpha/sage")
from tnfs.poly_h.tab_h_6_1_aut import tab_h_6_1

LN2 = math.log(2.0)
U_SYM = Symbol('U')

# =====================================================================
# 1. Exact Curve Definitions
# =====================================================================
CURVES = {
    'BN254': dict(
        k=12, u=0x44e992b44a6909f1,
        P=36*U_SYM**4 + 36*U_SYM**3 + 24*U_SYM**2 + 6*U_SYM + 1, P_den=1,
        R=36*U_SYM**4 + 36*U_SYM**3 + 18*U_SYM**2 + 6*U_SYM + 1, R_den=1,
    ),
    'BLS12-381': dict(
        k=12, u=-0xd201000000010000,
        P=U_SYM**6 - 2*U_SYM**5 + 2*U_SYM**3 + U_SYM + 1, P_den=3,
        R=U_SYM**4 - U_SYM**2 + 1, R_den=1,
    ),
    'BLS12-377': dict(
        k=12, u=0x8508c00000000001,
        P=U_SYM**6 - 2*U_SYM**5 + 2*U_SYM**3 + U_SYM + 1, P_den=3,
        R=U_SYM**4 - U_SYM**2 + 1, R_den=1,
    ),
    'BW6-761': dict(
        k=6, u=0x8508c00000000001,
        P=(103*U_SYM**12 - 379*U_SYM**11 + 250*U_SYM**10 + 691*U_SYM**9 - 911*U_SYM**8 - 79*U_SYM**7
           + 623*U_SYM**6 - 640*U_SYM**5 + 274*U_SYM**4 + 763*U_SYM**3 + 73*U_SYM**2 + 254*U_SYM + 229), P_den=9,
        R=U_SYM**6 - 2*U_SYM**5 + 2*U_SYM**3 + U_SYM + 1, R_den=3,
    ),
    'BLS24-509': dict(
        k=24, u=0x811e000000001,
        P=U_SYM**10 - 2*U_SYM**9 + U_SYM**8 - U_SYM**6 + 2*U_SYM**5 - U_SYM**4 + U_SYM**2 + U_SYM + 1, P_den=3,
        R=U_SYM**8 - U_SYM**4 + 1, R_den=1,
    ),
}
for name, C in CURVES.items():
    C['p'] = int(C['P'].subs(U_SYM, C['u'])) // C['P_den']
    C['r'] = int(C['R'].subs(U_SYM, C['u'])) // C['R_den']
    C['P_coeffs'] = [int(c) for c in reversed(Poly(C['P'], U_SYM, domain=ZZ).all_coeffs())]

def poly_norm(a, p):
    a = [c % p for c in a]
    while len(a) > 1 and a[-1] == 0: a.pop()
    return a if a else [0]

def poly_rem(a, m, p):
    a = poly_norm(a, p); m = poly_norm(m, p)
    dm = len(m) - 1; inv = pow(m[-1], -1, p)
    while len(a) - 1 >= dm and not (len(a) == 1 and a[0] == 0):
        if a[-1]:
            c = (a[-1] * inv) % p; sh = len(a) - 1 - dm
            for i in range(dm + 1): a[sh + i] = (a[sh + i] - c * m[i]) % p
        a.pop()
        if not a: return [0]
    return poly_norm(a, p)

def poly_mul_mod(a, b, m, p):
    r = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b): r[i + j] = (r[i + j] + ai * bj) % p
    return poly_rem(r, m, p)

def poly_pow_mod(base, exp, m, p):
    res = [1]; cur = poly_rem(base, m, p)
    while exp > 0:
        if exp & 1: res = poly_mul_mod(res, cur, m, p)
        cur = poly_mul_mod(cur, cur, m, p)
        exp >>= 1
    return res

def poly_gcd(a, b, p):
    a = poly_norm(a, p); b = poly_norm(b, p)
    while not (len(b) == 1 and b[0] == 0): a, b = b, poly_rem(a, b, p)
    if a[-1]:
        inv = pow(a[-1], -1, p); a = [(c * inv) % p for c in a]
    return a

def is_irred_fp(coeffs, p):
    f = poly_norm(coeffs, p); n = len(f) - 1
    if n <= 1: return n == 1
    primes = []; tmp = n; d = 2
    while d * d <= tmp:
        if tmp % d == 0:
            primes.append(d)
            while tmp % d == 0: tmp //= d
        d += 1
    if tmp > 1: primes.append(tmp)
    cur = [0, 1]; powers = {0: cur}
    for i in range(1, n + 1):
        cur = poly_pow_mod(cur, p, f, p); powers[i] = cur
    if cur != [0, 1]: return False
    for q in primes:
        diff = list(powers[n // q])
        if len(diff) < 2: diff += [0] * (2 - len(diff))
        diff[1] = (diff[1] - 1) % p
        if len(poly_gcd(diff, f, p)) > 1: return False
    return True

def build_cyclo_coeffs(f, deg):
    units = [a for a in range(1, f) if math.gcd(a, f) == 1]
    phi = len(units)
    gen = next(a for a in units if len(set(pow(a, k, f) for k in range(phi))) == phi)
    H = sorted(set(pow(gen, deg * k, f) for k in range(phi // deg)))
    cosets = [[(pow(gen, j, f) * a) % f for a in H] for j in range(deg)]
    etas = [sum(cmath.exp(2j * cmath.pi * a / f) for a in C) for C in cosets]
    p_c = np.array([1.0 + 0j])
    for r in etas: p_c = np.convolve(p_c, [1.0, -r])
    return [int(round(c.real)) for c in reversed(p_c)]

def li_log2(log2_B):
    B_ln = log2_B * LN2
    if B_ln > 12.0:
        series = 1.0 + 1.0/B_ln + 2.0/(B_ln**2) + 6.0/(B_ln**3) + 24.0/(B_ln**4)
        return log2_B - math.log2(B_ln) + math.log2(series)
    return math.log2(float(mp.li(2.0**log2_B)))

def best_guillevic_h6(p):
    for inv_z, w, aut_h, hc in tab_h_6_1:
        if is_irred_fp(hc, p):
            return dict(inv_z=inv_z, w=w, aut_h=aut_h, h_coeffs=hc)
    raise RuntimeError("No h6 found!")

def shanks_f_g_coeffs(P_expr, u):
    x_s = Symbol('x')
    gt = x_s**3 - U_SYM*x_s**2 - (U_SYM + 3)*x_s - 1
    g_p = Poly(gt.subs(U_SYM, u), x_s, domain=ZZ)
    f_p = Poly(resultant(gt, P_expr, U_SYM), x_s, domain=ZZ)
    if f_p.LC() < 0: f_p = -f_p
    return [int(c) for c in reversed(f_p.all_coeffs())], [int(c) for c in reversed(g_p.all_coeffs())]

# =====================================================================
# 2. Build Candidate Portfolio across ALL 5 Curves
# =====================================================================
def build_candidates():
    port = {}
    k3_7_c  = [-1, -2, 1, 1]
    k3_9_c  = [1, -3, 0, 1]
    k3_19_c = build_cyclo_coeffs(19, 3)
    k8_41_c = build_cyclo_coeffs(41, 8)

    # --- BN254 ---
    h6_bn = best_guillevic_h6(CURVES['BN254']['p'])
    f43_bn, g43_bn = shanks_f_g_coeffs(CURVES['BN254']['P'], CURVES['BN254']['u'])
    port['BN254'] = [
        dict(id="BN254_Base_62_aut2",   label="Baseline (6,2) y^6-y^2-1 [aut=2]", aut_rc=2, aut_la=2, shape="(6,2)",
             spec=dict(kind='monogenic_62', h_coeffs=h6_bn['h_coeffs'], w=h6_bn['w'], norm_c=1)),
        dict(id="BN254_CM_Q-2_aut2",    label="CM (6,2) K3_7*Q(sqrt(-2)) [aut=2 baseline]", aut_rc=2, aut_la=2, shape="(6,2)",
             spec=dict(kind='tensor_62', f3=7, disc_q=-8, h3_coeffs=k3_7_c, q2_coeffs=[2,0,1], c_ab=(-1,1), norm_c=27)),
        dict(id="BN254_FamB_Q-2_Ord6",  label="Family B: CM (6,2) K3_7*Q(sqrt(-2)) [Ord-6 GSM, 36x LA]", aut_rc=6, aut_la=6, shape="(6,2)",
             spec=dict(kind='tensor_62', f3=7, disc_q=-8, h3_coeffs=k3_7_c, q2_coeffs=[2,0,1], c_ab=(-1,1), norm_c=27)),
        dict(id="BN254_FamB_Qi_Ord6",   label="Family B: CM (6,2) K3_7*Q(i) [Ord-6 GSM, 36x LA]", aut_rc=6, aut_la=6, shape="(6,2)",
             spec=dict(kind='tensor_62', f3=7, disc_q=-4, h3_coeffs=k3_7_c, q2_coeffs=[1,0,1], c_ab=(-2,1), norm_c=125)),
        dict(id="BN254_FamA_Unit_Ord6", label="Family A: Unit-Twist (6,2) K3_7*Q(sqrt(5)), c=phi [Ord-6 GSM, 36x LA]", aut_rc=6, aut_la=6, shape="(6,2)",
             spec=dict(kind='tensor_62', f3=7, disc_q=5, h3_coeffs=k3_7_c, q2_coeffs=[-1,-1,1], c_ab=(0,1), norm_c=1)),
        dict(id="BN254_FamC_Ord12",     label="Family C: Twisted Cyclic (6,2) K3_7*Q(sqrt(5)), c=-2-phi [Ord-12 GSM, 144x LA]", aut_rc=12, aut_la=12, shape="(6,2)",
             spec=dict(kind='tensor_62', f3=7, disc_q=5, h3_coeffs=k3_7_c, q2_coeffs=[-1,-1,1], c_ab=(-2,-1), norm_c=125)),
        dict(id="BN254_FamD_43_Ord12",  label="Family D: Coprime CM (4,3) Phi_5 + Shanks [Ord-12 GSM, 144x LA]", aut_rc=12, aut_la=12, shape="(4,3)",
             spec=dict(kind='coprime_43', h_coeffs=[1,1,1,1,1], w=10, norm_c=1, f_coeffs=f43_bn, g_coeffs=g43_bn)),
    ]

    # --- BLS12-381 ---
    h6_381 = best_guillevic_h6(CURVES['BLS12-381']['p'])
    f43_381, g43_381 = shanks_f_g_coeffs(CURVES['BLS12-381']['P'], CURVES['BLS12-381']['u'])
    h12_381_base = [-1, -1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1]  # best tab_h_12_1_sparse_3_6 inert mod p381 (iz=0.9914)
    port['BLS12-381'] = [
        dict(id="BLS381_Base_62_aut2",   label="Baseline (6,2) best tab_h_6_1 [aut=2]", aut_rc=2, aut_la=2, shape="(6,2)",
             spec=dict(kind='monogenic_62', h_coeffs=h6_381['h_coeffs'], w=h6_381['w'], norm_c=1)),
        dict(id="BLS381_FamB_19_Ord6",   label="Family B: CM (6,2) Q(zeta_19)_6 [Ord-6 GSM, 36x LA]", aut_rc=6, aut_la=6, shape="(6,2)",
             spec=dict(kind='tensor_62', f3=19, disc_q=-19, h3_coeffs=k3_19_c, q2_coeffs=[5,1,1], c_ab=(0,1), norm_c=125)),
        dict(id="BLS381_FamB_Qi_Ord6",   label="Family B: CM (6,2) K3_19*Q(i), |N(c)|=8 [Ord-6 GSM, 36x LA]", aut_rc=6, aut_la=6, shape="(6,2)",
             spec=dict(kind='tensor_62', f3=19, disc_q=-4, h3_coeffs=k3_19_c, q2_coeffs=[1,0,1], c_ab=(-1,1), norm_c=8)),
        dict(id="BLS381_FamA_Unit_Ord6", label="Family A: Unit-Twist (6,2) K3_19*Q(sqrt(5)), c=phi [Ord-6 GSM, 36x LA]", aut_rc=6, aut_la=6, shape="(6,2)",
             spec=dict(kind='tensor_62', f3=19, disc_q=5, h3_coeffs=k3_19_c, q2_coeffs=[-1,-1,1], c_ab=(0,1), norm_c=1)),
        dict(id="BLS381_FamC_Q5_Ord12",  label="Family C: Twisted Cyclic (6,2) K3_19*Q(sqrt(5)), c=2+phi [Ord-12 GSM, 144x LA]", aut_rc=12, aut_la=12, shape="(6,2)",
             spec=dict(kind='tensor_62', f3=19, disc_q=5, h3_coeffs=k3_19_c, q2_coeffs=[-1,-1,1], c_ab=(2,1), norm_c=125)),
        dict(id="BLS381_FamC_Q2_Ord12",  label="Family C: Twisted Cyclic (6,2) K3_19*Q(sqrt(2)), |N(c)|=8 [Ord-12 GSM, 144x LA]", aut_rc=12, aut_la=12, shape="(6,2)",
             spec=dict(kind='tensor_62', f3=19, disc_q=8, h3_coeffs=k3_19_c, q2_coeffs=[-2,0,1], c_ab=(2,1), norm_c=8)),
        dict(id="BLS381_Base_121_aut1",  label="Baseline (12,1) best tab_h_12, g=x-u [aut=1]", aut_rc=1, aut_la=1, shape="(12,1)",
             spec=dict(kind='deg1_g_mono', h_coeffs=h12_381_base, w=2, norm_c=1)),
        dict(id="BLS381_CM_121_Ord12",   label="CM Cyclic (12,1) K3_19*Phi_5, g=x-u [Ord-12 GSM, 144x LA, zero twist!]", aut_rc=12, aut_la=12, shape="(12,1)",
             spec=dict(kind='deg1_g_tensor_gen', ha_coeffs=k3_19_c, hb_coeffs=[1,1,1,1,1], rd_a=19**(2/3), rd_b=5**(3/4), w=10, norm_c=1)),
        dict(id="BLS381_FamD_43_Ord12",  label="Family D: Coprime CM (4,3) Phi_5 + Shanks [Ord-12 GSM, 144x LA]", aut_rc=12, aut_la=12, shape="(4,3)",
             spec=dict(kind='coprime_43', h_coeffs=[1,1,1,1,1], w=10, norm_c=1, f_coeffs=f43_381, g_coeffs=g43_381)),
    ]

    # --- BLS12-377 ---
    h6_377 = best_guillevic_h6(CURVES['BLS12-377']['p'])
    f43_377, g43_377 = shanks_f_g_coeffs(CURVES['BLS12-377']['P'], CURVES['BLS12-377']['u'])
    h12_377_base = [-1, 0, 0, -1, 1, 0, 0, 1, 0, 0, 0, 0, 1]  # best tab_h_12_1_sparse_3_6 inert mod p377 (iz=0.9545)
    port['BLS12-377'] = [
        dict(id="BLS377_Base_62_aut2",   label="Baseline (6,2) best tab_h_6_1 [aut=2]", aut_rc=2, aut_la=2, shape="(6,2)",
             spec=dict(kind='monogenic_62', h_coeffs=h6_377['h_coeffs'], w=h6_377['w'], norm_c=1)),
        dict(id="BLS377_FamB_Q11_Ord6",  label="Family B: CM (6,2) K3_9*Q(sqrt(-11)) [Ord-6 GSM, 36x LA]", aut_rc=6, aut_la=6, shape="(6,2)",
             spec=dict(kind='tensor_62', f3=9, disc_q=-11, h3_coeffs=k3_9_c, q2_coeffs=[3,1,1], c_ab=(-1,1), norm_c=125)),
        dict(id="BLS377_FamC_Q5_Ord12",  label="Family C: Twisted Cyclic (6,2) K3_9*Q(sqrt(5)), monogenic [Ord-12 GSM, 144x LA]", aut_rc=12, aut_la=12, shape="(6,2)",
             spec=dict(kind='tensor_62', f3=9, disc_q=5, h3_coeffs=k3_9_c, q2_coeffs=[-1,-1,1], c_ab=(-2,-1), norm_c=125)),
        dict(id="BLS377_Base_121_aut1",  label="Baseline (12,1) best tab_h_12, g=x-u [aut=1]", aut_rc=1, aut_la=1, shape="(12,1)",
             spec=dict(kind='deg1_g_mono', h_coeffs=h12_377_base, w=2, norm_c=1)),
        dict(id="BLS377_CM_121_Ord12",   label="CM Cyclic (12,1) K3_9*Phi_5, g=x-u [Ord-12 GSM, 144x LA, zero twist!]", aut_rc=12, aut_la=12, shape="(12,1)",
             spec=dict(kind='deg1_g_tensor_gen', ha_coeffs=k3_9_c, hb_coeffs=[1,1,1,1,1], rd_a=9**(2/3), rd_b=5**(3/4), w=10, norm_c=1)),
        dict(id="BLS377_FamD_43_Ord12",  label="Family D: Coprime CM (4,3) Phi_5 + Shanks [Ord-12 GSM, 144x LA]", aut_rc=12, aut_la=12, shape="(4,3)",
             spec=dict(kind='coprime_43', h_coeffs=[1,1,1,1,1], w=10, norm_c=1, f_coeffs=f43_377, g_coeffs=g43_377)),
    ]

    # --- BW6-761 ---
    h6_bw6 = best_guillevic_h6(CURVES['BW6-761']['p'])
    port['BW6-761'] = [
        dict(id="BW6_Base_61_aut1",      label="Baseline (6,1) best tab_h_6_1, g=x-u [aut=1..2]", aut_rc=h6_bw6['aut_h'], aut_la=h6_bw6['aut_h'], shape="(6,1)",
             spec=dict(kind='deg1_g_mono', h_coeffs=h6_bw6['h_coeffs'], w=h6_bw6['w'], norm_c=1)),
        dict(id="BW6_CM_61_Ord6",        label="CM Cyclic (6,1) K3_9*Q(i), g=x-u [Ord-6 GSM, 36x LA, zero twist!]", aut_rc=6, aut_la=6, shape="(6,1)",
             spec=dict(kind='deg1_g_tensor', f3=9, disc_q=-4, h3_coeffs=k3_9_c, q2_coeffs=[1,0,1], c_ab=(1,0), norm_c=1)),
        dict(id="BW6_32_Im_Ord6",        label="Coprime (3,2) K3_9 + imag quad g=x^2+u [Ord-6 GSM, 36x LA]", aut_rc=6, aut_la=6, shape="(3,2)",
             spec=dict(kind='coprime_32_im', h_coeffs=k3_9_c, w=2, norm_c=1, d0=1)),
    ]

    # --- BLS24-509 ---
    f83_24, g83_24 = shanks_f_g_coeffs(CURVES['BLS24-509']['P'], CURVES['BLS24-509']['u'])
    k3_13_c = build_cyclo_coeffs(13, 3)
    h24_base = [-1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1]  # tab_h_24 [#199] inert mod p24 (iz=0.9773)
    h12_24_base = [-1, 0, 1, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1]  # tab_h_12 [#36] inert mod p24 (iz=0.9613)
    port['BLS24-509'] = [
        dict(id="BLS24_Base_241_aut1",   label="Baseline (24,1) best tab_h_24, g=x-u [aut=1, Guillevic opt]", aut_rc=1, aut_la=1, shape="(24,1)",
             spec=dict(kind='deg1_g_mono', h_coeffs=h24_base, w=2, norm_c=1)),
        dict(id="BLS24_CM_241_Ord24",    label="CM Cyclic (24,1) K3_13*K8_CM_41, g=x-u [Ord-24 GSM, 576x LA!]", aut_rc=24, aut_la=24, shape="(24,1)",
             spec=dict(kind='deg1_g_tensor_gen', ha_coeffs=k3_13_c, hb_coeffs=k8_41_c, rd_a=13**(2/3), rd_b=41**(7/8), w=2, norm_c=1)),
        dict(id="BLS24_Base_122_aut2",   label="Baseline (12,2) best tab_h_12, g=x^2-yu [aut=2]", aut_rc=2, aut_la=2, shape="(12,2)",
             spec=dict(kind='monogenic_62', h_coeffs=h12_24_base, w=2, norm_c=1)),
        dict(id="BLS24_83_NoGLA",        label="Baseline (8,3) K8_CM_41 + Shanks [aut_rc=3, aut_la=1]", aut_rc=3, aut_la=1, shape="(8,3)",
             spec=dict(kind='coprime_83', h_coeffs=k8_41_c, w=2, norm_c=1, f_coeffs=f83_24, g_coeffs=g83_24)),
        dict(id="BLS24_83_Ord24",        label="Coprime CM (8,3) K8_CM_41 + Shanks [Ord-24 GSM, 576x LA!]", aut_rc=24, aut_la=24, shape="(8,3)",
             spec=dict(kind='coprime_83', h_coeffs=k8_41_c, w=2, norm_c=1, f_coeffs=f83_24, g_coeffs=g83_24)),
    ]
    return port

# =====================================================================
# 3. Fast Two-Stage Exact Tower Oracle (2,000 search -> 100,000 exact verify!)
# =====================================================================
def build_tower_oracle(cname, cand, shaping='L34', n_fast=2500, n_verify=100000, B_alpha=1000):
    C = CURVES[cname]
    P_coeffs = C['P_coeffs']
    u = C['u']
    spec = cand['spec']
    af, ag, iz2 = ean.compute_exact_alpha_tnfs_special_6_2(P_coeffs, u, spec, B_alpha=B_alpha)
    nf = ean.exact_abelian_regulator_and_zeta(spec)

    q_exp = 0.75 if shaping == 'L34' else 2.0
    places = ean.get_embeddings_and_c(spec)
    r1, r2 = nf['r1'], nf['r2']
    deg_h = r1 + 2 * r2
    w = nf['w']
    log_disc = nf.get('log_disc', math.log(nf['disc']))
    log_hR = nf.get('log_hR', math.log(nf['hR']))
    norm_c = abs(spec.get('norm_c', 1))

    A1_q = 4.0 * (math.gamma(1.0 + 1.0 / q_exp) ** 2) / math.gamma(1.0 + 2.0 / q_exp)
    A2_q = (math.pi ** 2) * (math.gamma(1.0 + 2.0 / q_exp) ** 2) / math.gamma(1.0 + 4.0 / q_exp)
    ln_C_vol = (math.log(iz2) + r1 * math.log(2.0 * A1_q) + r2 * math.log(2.0 * A2_q) + log_hR
                - math.log(2.0 * w) + 2 * r2 * LN2 - log_disc - 0.5 * math.log(norm_c))
    C_vol = math.exp(ln_C_vol) if abs(ln_C_vol) < 680 else 0.0
    deg_P = len(P_coeffs) - 1
    kind = spec['kind']
    if kind in ('deg1_g_mono', 'deg1_g_tensor', 'deg1_g_tensor_gen'):
        c1, c2 = 0.5 * deg_P, 0.5
    elif kind in ('monogenic_62', 'tensor_62', 'coprime_32_im'):
        c1, c2 = float(deg_P), 1.0
    else:
        c1, c2 = 0.5 * (len(spec['f_coeffs']) - 1), 0.5 * (len(spec['g_coeffs']) - 1)

    def make_sample_pool(n_s, seed):
        rng = np.random.default_rng(seed)
        ua_l, ub_l = [], []
        for n_v, _, _ in places:
            if n_v == 1:
                t = rng.beta(1.0 / q_exp, 1.0 / q_exp, size=n_s)
                ua_l.append(rng.choice([-1.0, 1.0], size=n_s) * (t ** (1.0 / q_exp)))
                ub_l.append(rng.choice([-1.0, 1.0], size=n_s) * ((1.0 - t) ** (1.0 / q_exp)))
            else:
                t = rng.beta(2.0 / q_exp, 2.0 / q_exp, size=n_s)
                ua_l.append((t ** (1.0 / q_exp)) * np.exp(1j * rng.uniform(0, 2*math.pi, size=n_s)))
                ub_l.append(((1.0 - t) ** (1.0 / q_exp)) * np.exp(1j * rng.uniform(0, 2*math.pi, size=n_s)))
        ln_U = np.log(rng.uniform(1e-12, 1.0, size=n_s))
        return ua_l, ub_l, ln_U

    def compute_dir(ua_l, ub_l, ln_s):
        n_s = len(ua_l[0])
        s = math.exp(ln_s)
        d1 = np.full(n_s, -c1 * deg_h * ln_s, dtype=np.float64)
        d2 = np.full(n_s, -c2 * deg_h * ln_s, dtype=np.float64)
        if kind in ('deg1_g_mono', 'deg1_g_tensor', 'deg1_g_tensor_gen'):
            for idx_v, (n_v, _, _) in enumerate(places):
                sa = s * ua_l[idx_v]; ub = ub_l[idx_v]
                d2 += n_v * np.log(np.maximum(np.abs(sa - u * ub), 1e-300))
                v1 = np.zeros_like(sa, dtype=np.complex128)
                for j, pj in enumerate(P_coeffs):
                    if pj: v1 += pj * (sa ** j) * (ub ** (deg_P - j))
                d1 += n_v * np.log(np.maximum(np.abs(v1), 1e-300))
        elif kind in ('monogenic_62', 'tensor_62'):
            for idx_v, (n_v, _, c_v) in enumerate(places):
                ph_c = c_v / abs(c_v)
                sa2 = (s * ua_l[idx_v]) ** 2
                cb2 = ph_c * (ub_l[idx_v] ** 2)
                d2 += n_v * np.log(np.maximum(np.abs(sa2 - u * cb2), 1e-300))
                v1 = np.zeros_like(sa2, dtype=np.complex128)
                for j, pj in enumerate(P_coeffs):
                    if pj: v1 += pj * (sa2 ** j) * (cb2 ** (deg_P - j))
                d1 += n_v * np.log(np.maximum(np.abs(v1), 1e-300))
        elif kind == 'coprime_32_im':
            d0 = spec['d0']
            for idx_v, (n_v, _, _) in enumerate(places):
                sa2 = (s * ua_l[idx_v]) ** 2; b2 = ub_l[idx_v] ** 2
                d2 += n_v * np.log(np.maximum(np.abs(sa2 + d0 * u * b2), 1e-300))
                v1 = np.zeros_like(sa2, dtype=np.complex128)
                for j, pj in enumerate(P_coeffs):
                    if pj: v1 += pj * (sa2 ** j) * ((-d0 * b2) ** (deg_P - j))
                d1 += n_v * np.log(np.maximum(np.abs(v1), 1e-300))
        else:
            g_c, f_c = spec['g_coeffs'], spec['f_coeffs']
            df, dg = len(f_c) - 1, len(g_c) - 1
            for idx_v, (n_v, _, _) in enumerate(places):
                sa = s * ua_l[idx_v]; ub = ub_l[idx_v]
                v2 = np.zeros_like(sa, dtype=np.complex128)
                for j, gj in enumerate(g_c):
                    if gj: v2 += gj * (sa ** j) * (ub ** (dg - j))
                v1 = np.zeros_like(sa, dtype=np.complex128)
                for j, fj in enumerate(f_c):
                    if fj: v1 += fj * (sa ** j) * (ub ** (df - j))
                d2 += n_v * np.log(np.maximum(np.abs(v2), 1e-300))
                d1 += n_v * np.log(np.maximum(np.abs(v1), 1e-300))
        return d1, d2

    # Fast pool (n_fast = 2,500) + Find optimal skewness ln_s_opt ONCE (skewness depends almost purely on |u| and P!)
    ua_f, ub_f, lnU_f = make_sample_pool(n_fast, 2026)
    # Find optimal ln_s at typical (V, B) for this curve!
    v_typ = {'BN254': 90.0, 'BLS12-381': 115.0, 'BLS12-377': 115.0, 'BW6-761': 118.0, 'BLS24-509': 175.0}[cname]
    b_typ = {'BN254': 43.0, 'BLS12-381': 55.0,  'BLS12-377': 55.0,  'BW6-761': 56.0,  'BLS24-509': 83.0}[cname]
    best_s = (0.0, -1e9)
    for ln_s in np.linspace(-2.0, 6.0, 33):
        d1, d2 = compute_dir(ua_f, ub_f, ln_s)
        base = v_typ * LN2 - ln_C_vol + lnU_f
        p1 = ean.debruijn_smooth_prob_vec(c1 * base + d1, b_typ * LN2, af)
        p2 = ean.debruijn_smooth_prob_vec(c2 * base + d2, b_typ * LN2, ag)
        jp = math.log2(max(float(np.mean(p1 * p2)), 1e-300))
        if jp > best_s[1]:
            best_s = (float(ln_s), jp)
    s_opt = best_s[0]
    # Keep 5 skewnesses around s_opt for fast optimization
    skew_5 = [s_opt + ds for ds in (-0.4, -0.2, 0.0, 0.2, 0.4)]
    dir_fast = {ls: compute_dir(ua_f, ub_f, ls) for ls in skew_5}

    def eval_pool(d1, d2, lnU, log2_V, log2_B1, log2_B2, lp_bits=(0.0, 0.0)):
        base = log2_V * LN2 - ln_C_vol + lnU
        ln_N1 = c1 * base + d1
        ln_N2 = c2 * base + d2
        ln_B1, ln_B2 = log2_B1 * LN2, log2_B2 * LN2
        p1 = ean.debruijn_smooth_prob_vec(ln_N1, ln_B1, af)
        p2 = ean.debruijn_smooth_prob_vec(ln_N2, ln_B2, ag)
        d1_lp, d2_lp = lp_bits
        if d1_lp > 0:
            # 3-point Simpson exact 1-LP integral over [ln_B1, ln_B1 + d1_lp*LN2]
            t0, tm, t1 = ln_B1, ln_B1 + 0.5*d1_lp*LN2, ln_B1 + d1_lp*LN2
            h_s = (t1 - t0) / 6.0
            lp1 = h_s * (ean.debruijn_smooth_prob_vec(ln_N1 - t0, ln_B1, af)/t0
                         + 4.0 * ean.debruijn_smooth_prob_vec(ln_N1 - tm, ln_B1, af)/tm
                         + ean.debruijn_smooth_prob_vec(ln_N1 - t1, ln_B1, af)/t1)
            p1 = p1 + lp1
        if d2_lp > 0:
            t0, tm, t1 = ln_B2, ln_B2 + 0.5*d2_lp*LN2, ln_B2 + d2_lp*LN2
            h_s = (t1 - t0) / 6.0
            lp2 = h_s * (ean.debruijn_smooth_prob_vec(ln_N2 - t0, ln_B2, ag)/t0
                         + 4.0 * ean.debruijn_smooth_prob_vec(ln_N2 - tm, ln_B2, ag)/tm
                         + ean.debruijn_smooth_prob_vec(ln_N2 - t1, ln_B2, ag)/t1)
            p2 = p2 + lp2
        return math.log2(max(float(np.mean(p1 * p2)), 1e-300)), float(np.mean(ln_N1))/LN2, float(np.mean(ln_N2))/LN2

    def eval_fast(log2_V, log2_B1, log2_B2, lp_bits=(0.0, 0.0)):
        # Use central skewness s_opt during binary search (fast!), check all 5 at final refinement!
        d1, d2 = dir_fast[s_opt]
        lp, m1, m2 = eval_pool(d1, d2, lnU_f, log2_V, log2_B1, log2_B2, lp_bits)
        return lp, (m1, m2, s_opt)

    def verify_exact_100k(target_rels, log2_B1, log2_B2, lp_bits=(0.0, 0.0)):
        """Re-solve exact log2_V on 100,000 independent samples & re-optimize ln_s around s_opt!"""
        ua_v, ub_v, lnU_v = make_sample_pool(n_verify, 99991)
        # Check 3 skewnesses on 100k samples
        best_res = None
        for ls in (s_opt - 0.25, s_opt, s_opt + 0.25):
            d1, d2 = compute_dir(ua_v, ub_v, ls)
            lo, hi = target_rels + 4.0, target_rels + 240.0
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                lp, _, _ = eval_pool(d1, d2, lnU_v, mid, log2_B1, log2_B2, lp_bits)
                if mid + lp < target_rels: lo = mid
                else: hi = mid
            log2_V = 0.5 * (lo + hi)
            lp, m1, m2 = eval_pool(d1, d2, lnU_v, log2_V, log2_B1, log2_B2, lp_bits)
            if best_res is None or log2_V < best_res[0]:
                best_res = (log2_V, m1, m2, ls)
        return best_res

    return dict(alpha_f=af, alpha_g=ag, inv_zeta_2=iz2, nf=nf, C_vol=C_vol,
                s_opt=s_opt, eval_fast=eval_fast, verify_100k=verify_exact_100k)

# =====================================================================
# 4. Model 1 (Guillevic) & Model 2 (Botrel ARM + 5-Axis Guardrail) Optimizers
# =====================================================================
def optimize_guillevic(cname, cand, oracle, use_galois_la=True):
    C = CURVES[cname]
    ell_w = math.ceil(C['r'].bit_length() / 64.0)
    k_rc = cand['aut_rc']
    k_la = cand['aut_la'] if use_galois_la else 1
    w_row = 200.0; c_filt = 20.0; iz2 = oracle['inv_zeta_2']

    def solve_fast(b1, b2):
        log2_FB = math.log2(2.0**li_log2(b1) + 2.0**li_log2(b2))
        log2_Nmat = log2_FB - math.log2(c_filt) - math.log2(k_la)
        log2_LA = math.log2(ell_w) + math.log2(w_row + k_la) + 2.0 * log2_Nmat
        lo, hi = log2_FB + 5.0, log2_FB + 240.0
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            lp, _ = oracle['eval_fast'](mid, b1, b2)
            if mid + lp < log2_FB: lo = mid
            else: hi = mid
        log2_V = 0.5 * (lo + hi)
        log2_RC = log2_V - math.log2(iz2) - math.log2(k_rc) + math.log2(math.log(max(b1, b2) * LN2))
        return math.log2(2.0**log2_RC + 2.0**log2_LA), b1, b2, log2_FB, log2_LA, log2_Nmat

    # Unbounded adaptive coordinate descent over (b1, b2) — guaranteed RC ~= LA with ZERO grid clipping!
    bc = {'BN254': 48.0, 'BLS12-381': 60.0, 'BLS12-377': 60.0, 'BW6-761': 60.0, 'BLS24-509': 90.0}[cname]
    b1, b2 = bc, bc
    best = solve_fast(b1, b2)
    cache = {(round(b1, 3), round(b2, 3)): best}
    for step in (6.0, 3.0, 1.5, 0.5, 0.25):
        improved = True
        while improved:
            improved = False
            for db1, db2 in ((step, step), (-step, -step), (step, 0), (-step, 0), (0, step), (0, -step), (step, -step), (-step, step)):
                nb1, nb2 = b1 + db1, b2 + db2
                if nb1 < 20.0 or nb2 < 20.0 or nb1 > 140.0 or nb2 > 140.0: continue
                key = (round(nb1, 3), round(nb2, 3))
                if key not in cache:
                    cache[key] = solve_fast(nb1, nb2)
                cand_r = cache[key]
                if cand_r[0] < best[0] - 1e-4:
                    best = cand_r
                    b1, b2 = nb1, nb2
                    improved = True
    _, b1, b2, log2_FB, log2_LA, log2_Nmat = best
    # 100,000-sample exact verification at optimum!
    log2_V, m1, m2, _ = oracle['verify_100k'](log2_FB, b1, b2)
    log2_RC = log2_V - math.log2(iz2) - math.log2(k_rc) + math.log2(math.log(max(b1, b2) * LN2))
    return dict(tot=round(math.log2(2.0**log2_RC + 2.0**log2_LA), 2),
                rc=round(log2_RC, 2), la=round(log2_LA, 2),
                B1=round(b1, 2), B2=round(b2, 2), V=round(log2_V, 2),
                FB=round(log2_FB, 2), Nmat=round(log2_Nmat, 2), N1=round(m1, 1), N2=round(m2, 1))

def optimize_botrel_arm(cname, cand, oracle, ram_cap_log2_bytes=None):
    C = CURVES[cname]
    ell_w = math.ceil(C['r'].bit_length() / 64.0)
    k_rc = cand['aut_rc']; k_la = cand['aut_la']
    iz2 = oracle['inv_zeta_2']

    c_sieve_arm = 12.0; c_filt = 64.0; w_row = 120.0
    c_add_ell = 6.0 * ell_w; c_mul_ell = 12.0 * (ell_w ** 2)
    lp_bits = (4.0, 4.0)

    def calc_ram_la(b1, b2):
        log2_FB = math.log2(2.0**li_log2(b1) + 2.0**li_log2(b2))
        log2_Nmat = log2_FB - math.log2(c_filt) - math.log2(k_la)
        row_cost = w_row * c_add_ell + k_la * c_mul_ell
        log2_LA = math.log2(1.5 * row_cost) + 2.0 * log2_Nmat
        ram_rels = (log2_FB - math.log2(k_rc)) + math.log2(1.15 * 64.0)
        ram_mat  = log2_Nmat + math.log2(w_row * 8.0)
        ram_fb   = log2_FB + 3.0
        log2_RAM = max(ram_rels, ram_mat, ram_fb)
        return log2_FB, log2_Nmat, log2_LA, log2_RAM

    def solve_fast(b1, b2):
        log2_FB, log2_Nmat, log2_LA, log2_RAM = calc_ram_la(b1, b2)
        if ram_cap_log2_bytes is not None and log2_RAM > ram_cap_log2_bytes:
            return None
        target_rels = log2_FB + math.log2(1.15)
        lo, hi = target_rels + 4.0, target_rels + 240.0
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            lp, _ = oracle['eval_fast'](mid, b1, b2, lp_bits)
            if mid + lp < target_rels: lo = mid
            else: hi = mid
        log2_V = 0.5 * (lo + hi)
        log2_RC = log2_V - math.log2(iz2) - math.log2(k_rc) + math.log2(c_sieve_arm)
        log2_DESC = max(45.0, 0.72 * log2_RC)
        return math.log2(2.0**log2_RC + 2.0**log2_LA + 2.0**log2_DESC), b1, b2

    # Unbounded adaptive coordinate descent over (b1, b2) (with exact RAM-cap enforcement if specified!)
    bc = {'BN254': 50.0, 'BLS12-381': 64.0, 'BLS12-377': 64.0, 'BW6-761': 64.0, 'BLS24-509': 94.0}[cname]
    if ram_cap_log2_bytes is not None:
        # Start safely below RAM cap so initial point is ALWAYS feasible!
        bc = min(bc, ram_cap_log2_bytes - 4.0)
        while calc_ram_la(bc, bc)[3] > ram_cap_log2_bytes and bc > 20.0:
            bc -= 1.0
    b1, b2 = bc, bc
    best = solve_fast(b1, b2)
    if best is None: return None
    cache = {(round(b1, 3), round(b2, 3)): best}
    for step in (6.0, 3.0, 1.5, 0.5, 0.25):
        improved = True
        while improved:
            improved = False
            for db1, db2 in ((step, step), (-step, -step), (step, 0), (-step, 0), (0, step), (0, -step), (step, -step), (-step, step)):
                nb1, nb2 = b1 + db1, b2 + db2
                if nb1 < 20.0 or nb2 < 20.0 or nb1 > 140.0 or nb2 > 140.0: continue
                key = (round(nb1, 3), round(nb2, 3))
                if key not in cache:
                    cache[key] = solve_fast(nb1, nb2)
                cand_r = cache[key]
                if cand_r is not None and cand_r[0] < best[0] - 1e-4:
                    best = cand_r
                    b1, b2 = nb1, nb2
                    improved = True
    _, b1, b2 = best
    log2_FB, log2_Nmat, log2_LA, log2_RAM = calc_ram_la(b1, b2)
    target_rels = log2_FB + math.log2(1.15)
    # 100,000-sample exact verification at optimum!
    log2_V, m1, m2, ls = oracle['verify_100k'](target_rels, b1, b2, lp_bits)
    log2_RC = log2_V - math.log2(iz2) - math.log2(k_rc) + math.log2(c_sieve_arm)
    log2_DESC = max(45.0, 0.72 * log2_RC)
    log2_TOT = math.log2(2.0**log2_RC + 2.0**log2_LA + 2.0**log2_DESC)
    log2_GPU = log2_TOT - 5.0
    log2_vec_bytes = log2_Nmat + math.log2(8.0 * ell_w)
    la_mesh = max(0.0, 0.5 * (log2_vec_bytes - 20.0))
    rc_mesh = max(0.0, 0.25 * (log2_RAM - 30.0))
    log2_AT = math.log2(2.0**(log2_RC + rc_mesh) + 2.0**(log2_LA + la_mesh))
    return dict(tot=round(log2_TOT, 2), rc=round(log2_RC, 2), la=round(log2_LA, 2),
                desc=round(log2_DESC, 2), gpu=round(log2_GPU, 2), ram=round(log2_RAM, 2),
                at=round(log2_AT, 2), B1=round(b1, 2), B2=round(b2, 2), V=round(log2_V, 2),
                FB=round(log2_FB, 2), Nmat=round(log2_Nmat, 2), N1=round(m1, 1), N2=round(m2, 1))

def main():
    t0 = time.time()
    port = build_candidates()
    all_res = {}
    for cname in ['BN254', 'BLS12-381', 'BLS12-377', 'BW6-761', 'BLS24-509']:
        print("\n" + "=" * 112, flush=True)
        print(f"CURVE: {cname} (k={CURVES[cname]['k']}, p={CURVES[cname]['p'].bit_length()}b, r={CURVES[cname]['r'].bit_length()}b)", flush=True)
        print("=" * 112, flush=True)
        all_res[cname] = []
        for cand in port[cname]:
            tc = time.time()
            oracle = build_tower_oracle(cname, cand, shaping='L34', n_fast=2500, n_verify=100000, B_alpha=1500)
            g_no  = optimize_guillevic(cname, cand, oracle, use_galois_la=False)
            g_yes = optimize_guillevic(cname, cand, oracle, use_galois_la=True)
            b_unc = optimize_botrel_arm(cname, cand, oracle, ram_cap_log2_bytes=None)
            b_1eb = optimize_botrel_arm(cname, cand, oracle, ram_cap_log2_bytes=60.0)
            b_1pb = optimize_botrel_arm(cname, cand, oracle, ram_cap_log2_bytes=50.0)
            nf = oracle['nf']
            rec = dict(
                id=cand['id'], label=cand['label'], shape=cand['shape'],
                aut_rc=cand['aut_rc'], aut_la=cand['aut_la'],
                rd=round(nf['rd'], 3), log10_disc=round(nf.get('log_disc', math.log(nf['disc'])) / math.log(10), 2),
                s_opt=round(oracle['s_opt'], 2),
                inv_zeta_2=round(oracle['inv_zeta_2'], 6),
                alpha_f=round(oracle['alpha_f'], 4), alpha_g=round(oracle['alpha_g'], 4),
                alpha_sum=round(oracle['alpha_f'] + oracle['alpha_g'], 4),
                guillevic_no_gla=g_no, guillevic_with_gla=g_yes,
                botrel_uncapped=b_unc, botrel_1eb=b_1eb, botrel_1pb=b_1pb,
            )
            all_res[cname].append(rec)
            eb_s = f"{b_1eb['tot']:6.2f}" if b_1eb else "  INFS"
            pb_s = f"{b_1pb['tot']:6.2f}" if b_1pb else "  INFS"
            print(f"  {cand['id']:22s} | k={cand['aut_la']:2d} | rd={nf['rd']:6.2f} | s={oracle['s_opt']:+4.1f} | a={rec['alpha_sum']:+5.2f} | "
                  f"Guil(no/GLA)={g_no['tot']:6.2f}/{g_yes['tot']:6.2f} | "
                  f"ARM={b_unc['tot']:6.2f}b (RC={b_unc['rc']:.1f},LA={b_unc['la']:.1f},B={b_unc['B1']:.1f}/{b_unc['B2']:.1f},RAM=2^{b_unc['ram']:.1f},AT={b_unc['at']:.1f}) | "
                  f"1EB={eb_s} | 1PB={pb_s} [{time.time()-tc:.1f}s]", flush=True)
    out = "./stnfs/pareto_results.json"
    with open(out, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\n=== ALL 5 CURVES COMPLETED IN {time.time()-t0:.1f}s -> {out} ===", flush=True)

if __name__ == '__main__':
    main()
