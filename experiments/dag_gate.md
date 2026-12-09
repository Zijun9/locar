# DAG++-style gate for prompt repetition

Question. Can a gate in the style of DAG++ (ICSE 2025) decide when to apply prompt repetition better than the readout or top-1 gates?

Design (`tpu/analyze_dag.py`, feature run `tpu/tf_eval.py --target_pred`). From the plain greedy generation take the predicted first identifier. Rule (a): fire if that identifier does not occur in the prompt. Rule (b): fire if the minimum probability over its subtokens is below τ (scored teacher-forced on the model's own prediction, no gold). τ by strict two-fold. Fix = repeat or repeat_filt, teacher-forced prefix metric.

Status. Done (2026-11-07).

Results. AUROC for "the fix helps" among items where the fix changes the outcome: rule (a) 0.50 to 0.57, min subtoken probability 0.61 to 0.67. Gated nets over all items: repeat_filt GDN +0.6, DN +0.5, GLA +2.2 (always-on +2.4); repeat GDN −0.1, DN +0.2, GLA +0.6.

Files: `results_tpu/gate_dag_repeat.md`, `results_tpu/gate_dag_repeatfilt.md`.

What it decided. The minimum probability is a better signal than rule (a), but the gated nets are no better than the existing gates. Prompt repetition stays a negative result.
