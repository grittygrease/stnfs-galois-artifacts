"""
Workstream 1B: Exact Order-12-Preserving Polynomial Shift Optimization (U' = U + s)!
For any integer shift s in [-15, 15]:
  g_s(x) = x^2 - c * (u + s)
  f_s(x) = c^{deg P} * P(x^2/c - s)
Preserves:
  - Exact cyclic order-12 automorphism sigma(y)=sigma_h(y), sigma(x)=gamma*x
  - Exact Theorem 30(a) (nr(R_1) = nr(R_2) = 0, since P(U-s) has identical real roots = 0!)
  - Exact |N(c)| (ZERO twist norm penalty!)
Optimizes Murphy-style combined score: alpha_f(s) + alpha_g(s) + norm_shift(s) (in base e)!
"""
import math, sys
import sympy as sp
from sympy import Poly, Symbol, ZZ

sys.path.insert(0, "./stnfs")
import exact_alpha_and_norms as ean
from pareto_ledger_optimizer import CURVES, build_cyclo_coeffs

U = Symbol('U')

def search_shifts(cname, spec, s_range=range(-12, 13), B_alpha=600):
    C = CURVES[cname]
    u = C['u']
    P_expr = C['P']
    P0_c = C['P_coeffs']
    # Measure baseline L2 norm of P0 coefficients
    base_l2 = math.sqrt(sum(c*c for c in P0_c))
    results = []
    for s in s_range:
        Ps_expr = sp.expand(P_expr.subs(U, U - s))
        Ps_c = [int(c) for c in reversed(Poly(Ps_expr, U, domain=ZZ).all_coeffs())]
        us = u + s
        af, ag, _ = ean.compute_exact_alpha_tnfs_special_6_2(Ps_c, us, spec, B_alpha=B_alpha)
        # Norm penalty on side 1 from larger coeffs of P(U - s): roughly deg_h * ln(||P_s|| / ||P_0||)
        # (Wait: for small |s|, check exact log ratio of max/L2 coeff * deg_h!)
        ps_l2 = math.sqrt(sum(c*c for c in Ps_c))
        norm_pen = 6.0 * math.log(ps_l2 / base_l2)
        eff_score = (af + ag) + norm_pen
        results.append((eff_score, s, af, ag, af + ag, norm_pen))
    results.sort(key=lambda z: z[0])
    s0_rec = next(r for r in results if r[1] == 0)
    print(f"\n=== Shift Search: {cname} ({spec.get('tag','')}) ===")
    print(f"  s=  0 (unshifted): alpha_f={s0_rec[2]:+6.3f}, alpha_g={s0_rec[3]:+6.3f}, sum={s0_rec[4]:+6.3f}, norm_pen={s0_rec[5]:+5.2f}, eff={s0_rec[0]:+6.3f}")
    for eff, s, af, ag, asum, npen in results[:5]:
        print(f"  s={s:+3d}            : alpha_f={af:+6.3f}, alpha_g={ag:+6.3f}, sum={asum:+6.3f}, norm_pen={npen:+5.2f}, eff={eff:+6.3f} (gain vs s=0: {eff - s0_rec[0]:+6.3f} nat = {(eff - s0_rec[0])/math.log(2):+5.2f} bits)")

k3_7 = [-1, -2, 1, 1]
k3_9 = [1, -3, 0, 1]
k3_19 = build_cyclo_coeffs(19, 3)

search_shifts('BN254', dict(tag='Ord-12 K3_7*Q(sqrt(5))', kind='tensor_62', f3=7, disc_q=5, h3_coeffs=k3_7, q2_coeffs=[-1,-1,1], c_ab=(-2,-1), norm_c=125), range(-10, 11), 500)
search_shifts('BLS12-381', dict(tag='Ord-12 K3_19*Q(sqrt(2))', kind='tensor_62', f3=19, disc_q=8, h3_coeffs=k3_19, q2_coeffs=[-2,0,1], c_ab=(2,1), norm_c=8), range(-10, 11), 500)
search_shifts('BLS12-377', dict(tag='Ord-12 K3_9*Q(sqrt(5))', kind='tensor_62', f3=9, disc_q=5, h3_coeffs=k3_9, q2_coeffs=[-1,-1,1], c_ab=(-2,-1), norm_c=125), range(-10, 11), 500)
