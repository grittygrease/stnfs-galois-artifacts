# Companion Artifacts for STNFS Galois Towers & BN254 Peeling / Early-Abort Papers

**Author:** Nick Sullivan (Independent Researcher)  
**Licenses:** Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

This standalone repository contains the machine-checked **Lean 4** proofs, deterministic Python verification engines, and Rust micro-benchmarks supporting two cryptanalytic papers:

1. *Co-Designing Special and Twisted STNFS Towers with High-Order Galois Linear Algebra* (Paper 1)
2. *The Sub-Critical Peeling Mirage and Multi-Stage Early-Abort Descent in BN254 Special Tower NFS* (Paper 2)

## Repository Structure

```text
lean/
  StnfsTheorems.lean                  # 8 zero-axiom, zero-sorry Lean 4 theorems (Hilbert-90 obstruction,
                                      # unconditional V_2 = 0, L_{3/4} & norm isometries, least-K gates)
stnfs-galois/
  python/                             # Tier-1 algebra, Tier-2 empirical smoothness & 1D-kernel GSM DLOG,
                                      # Tier-3 five-axis cost ledger & pareto_results.json
  rust-ws2-bench/                     # 100k-sample L_{3/4} norm shootout, real 2-LP & Signed-Shoup NTT3
  rust-ws3-sge-bw/                    # Galois-compressed SGE percolation (U=2^14..2^19) & BW Hankel audit
bn254-early-abort/
  reproduce_deepmind_affine_root.py   # From-scratch 1024-bit affine-root & Thm 3.1 reproduction
  verify_molloy_cooper_peeling.py     # Thm 3.1 left Riemann sums & BN254 0.4 peeling survival gap check
```

## Quick Reproduction

```bash
# 1. Verify Lean 4 proofs (requires Lean 4; zero external dependencies or Mathlib needed)
lean lean/StnfsTheorems.lean

# 2. Run BN254 Theorem 3.1 + Molloy-Cooper peeling survival audit (pure Python stdlib)
python3 bn254-early-abort/verify_molloy_cooper_peeling.py
python3 bn254-early-abort/reproduce_deepmind_affine_root.py

# 3. Inspect precomputed five-axis STNFS Pareto ledgers and Rust benchmark outputs
cat stnfs-galois/rust-ws2-bench/results.txt
cat stnfs-galois/rust-ws3-sge-bw/results.txt
```

## Disclosure of AI Assistance

In accordance with the IACR Policy on Generative AI and Large Language Models, substantive assistance from generative AI systems (Google DeepMind Gemini models within Antigravity) was used in drafting exploration scripts and proof tactics. Every theorem in `lean/StnfsTheorems.lean` is independently checked by the Lean 4 kernel with zero custom axioms and zero `sorry` placeholders, and every numerical script runs deterministically.
