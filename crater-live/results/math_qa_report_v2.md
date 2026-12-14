# math_qa report v2 (max_tokens 2000), recount from raw per-row files (gpuhost results/aim_probe/*.math_qa.json)

Grading rule: ok is a list of per-value booleans. Per-type cells (mul, sqrt, trig, chain_*) count an item correct only if all(ok); trig has 2 values (tan, cos), so the 'trig' column needs both, and 'trig tan' / 'trig cos' count each value separately (same rule as the older report results/aim_probe/math_qa_report.md, which is kept unchanged). t4_u60 is added; the older report lacks it.

Totals out of 40 under the two counting rules:

| model | strict all(ok) (trig needs tan AND cos) | trig counted by tan value only |
|---|---|---|
| base | 26/40 | 26/40 |
| t2_25 | 16/40 | 17/40 |
| t2_final | 18/40 | 19/40 |
| t4_u60 | 13/40 | 15/40 |

Note: the counts quoted earlier (base 26, T2 25 17, T2 final 19, T4 u60 15) match the right-hand column (trig by first value, tan); the strict all(ok) recount of the raw rows gives 26 / 16 / 18 / 13. The only difference is the 6 trig items, where cos is wrong in 1 (T2 25), 1 (T2 final) and 2 (T4 u60) items. Non-trig items (34) are identical under both rules.

Accuracy per item type (items fully correct; trig graded per value in the two right columns)

| model | mul | sqrt | trig | chain_given | chain_nogiven | trig tan | trig cos | cut-off share | median tokens chain_given | median tokens chain_nogiven | top 3 error kinds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 8/8 | 5/6 | 5/6 | 4/10 | 4/10 | 5/6 | 5/6 | 3/40 | 294 | 368 | arith_slip_chain_other x7, no_boxed_or_cut_off x3, wrong_formula_sign_order x3 |
| t2_25 | 6/8 | 4/6 | 4/6 | 2/10 | 0/10 | 5/6 | 4/6 | 5/40 | 600 | 621 | wrong_tan_cos_value x11, arith_slip_chain_other x6, no_boxed_or_cut_off x5 |
| t2_final | 6/8 | 6/6 | 4/6 | 0/10 | 2/10 | 5/6 | 4/6 | 1/40 | 580 | 561 | arith_slip_chain_other x11, wrong_tan_cos_value x7, arith_slip_multiply_divide x2 |
| t4_u60 | 4/8 | 6/6 | 3/6 | 0/10 | 0/10 | 5/6 | 3/6 | 1/40 | 652 | 530 | wrong_tan_cos_value x11, arith_slip_chain_other x9, arith_slip_multiply_divide x4 |

Wrong chain items: first failing step (HEURISTIC: regex on numbers after dy / t2 / sqrt|t= / speed / power in the reply vs recomputed values, 3% tolerance; 'no/cut' = no boxed answer)

| model | failed step counts |
|---|---|
| base | dy x11, no/cut x1 |
| t2_25 | speed x7, dy x6, no/cut x3, sqrt_t x1, t2 x1 |
| t2_final | dy x8, speed x6, sqrt_t x1, power x1, t2 x1, no/cut x1 |
| t4_u60 | speed x8, power x5, no_parse x2, dy x2, no/cut x1, sqrt_t x1, t2 x1 |
