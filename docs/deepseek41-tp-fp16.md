# Experimental FP16 routed experts

This depends on compact TP2 (#135). Start with its working 1214 IQ3 configuration
on two peer-accessible Ada GPUs. Add `BASALT_DS41_TP_FP16=1` to that environment
to opt in. Unset it for the usual integer products. A rejected layout fails at
startup. This path requires x86-64 AVX2, FMA and F16C, 5120 input columns, 2304
hidden columns, 40 layers and a positive SwiGLU clamp. Each layer must have one
gate/up type (Q3_K, IQ2_XXS, IQ2_XS, IQ3_XXS or IQ2_S) and one down type
(Q3_K, IQ3_S or MXFP4).

The input and clamped SwiGLU output round to FP16. Packed weights reconstruct
to FP32 on demand. The CPU keeps the same 32 partial sums, reduction order
and two down-column ranges as the GPUs. A prompt group with at least twelve
entries per expert on average shares sixteen weight rows across up to 32
entries. Decode and sparse groups reuse one row across at most four entries.
Neither path expands a persistent weight bank.

To check the arithmetic on the actual weights, build `ds41_tp_fp16_parity`
and run `build/ds41_tp_fp16_parity /path/to/1214.basalt` with both GPUs free.
It checks both kernels bitwise, including empty groups and nontrivial row maps,
then compares the joined GPU outputs to CPU rows. This checks individual experts.
Prompt weights the two partial sums before the join and decode weights after
the join. Neither full-session bitwise equality nor an answer quality gain is
guaranteed. Expect a throughput cost, especially for long prompts.
