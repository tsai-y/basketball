"""Isolated Exp 9: Conditional Factorized Dual-Head p(t|x)p(m|t,x) on promoted Swin3D-T 8-class + Section 3.1 baseline.

Capacity-matched (exact 27,856,622 params), exact joint 8-class NLL = CE(type) + BCE(make | true_type),
exact CPU+CUDA RNG parity before first training forward against s24 3.1 single-head baseline.
"""
