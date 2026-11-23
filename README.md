# Vocabulary-constrained decoding for LLM ICD-10-CM coding

Code for the paper *Vocabulary-Constrained Decoding for LLM-Based ICD-10 Coding: Eliminating
Invalid Codes Without Retraining*. It runs six ways of handling codes that do not exist
(D0 free, D1 delete, D2 rule repair, D3 re-ask, D4 constrained greedy, D5 constrained beam)
with LLaMA-3-8B-Instruct and BioMistral-7B, and writes every table, the figure and the in-text
numbers. It uses no result of any other study.

## Run it

Needed once: a Colab secret `HF_TOKEN`, and the licence accepted on the
[LLaMA-3 page](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) with the same account.

1. Open `notebooks/01_run_model.ipynb` on a **T4 GPU** runtime. Set `MODEL` in Cell 1.
2. Run Cells 1-5. Cell 3 must show no failed and no skipped test and print `tests PASSED`, Cell 4 `SELFCHECK PASSED`. In Cell 5 check
   that few outputs hit the token cap (see decision 5 below).
3. Run Cells 6 and 7. After a disconnect: Cells 1-3, then the cell that stopped.
4. Repeat with the other model.
5. Open `notebooks/02_analysis.ipynb` on a **CPU** runtime and run its cell. Results are in
   `RUN/reports/`.

Tests (no GPU): `python -m pytest -q`

## Where each paper element is computed

| Paper | Output in `RUN/reports/` | Code |
|---|---|---|
| Table II | `table_II` | `data.py`, `tree.py` |
| Table III (both sets) | `table_III_*`, `table_III_standard_*` | `analyze.metrics` |
| Table IV and examples | `table_IV`, `fate_examples` | `analyze.fate` |
| Table V, Figure 1 | `table_V_*`, `fig1_length.png` | `analyze.by_length` |
| Table VI | `table_VI` | `analyze.collateral` |
| Tables VII, X | `table_VII`, `table_X` | `analyze.hypothesis_tests`, `verdict` |
| Table VIII | `table_VIII` | `tables.py` |
| Table IX | `table_IX_*` | `analyze.cost` |
| In-text numbers | `paper_numbers.md` | `tables.make_paper_numbers` |
| Appendix C tests | `tree_<model>.json` in `RUN` | `tree.check_tree` |

## Decisions where the paper is silent (state these in the paper)

1. **V** is the 74,044 billable codes of the CDC FY2024 release. Category headers such as `E11`
   are not in V, so a model that writes one has written an invalid code; how many invalid codes
   are headers is reported in `paper_numbers.md`.
2. **Stress set**: 60 notes per code length (20 each with 1, 2 and 3 codes), 300 notes and 600
   codes in all; all codes of a note have the same length. The official long description is used
   verbatim. The negated and the family-history condition come from other chapters (first letter).
3. **Standard set**: 300 notes from 75 condition templates (two template codes are not billable
   in FY2024 and were dropped). Seed 2027.
4. **Split**: 30% development, 70% test, seed 2027; within each length and note size on the stress set.
5. **Token cap**: 200 new tokens for all modes, to be confirmed on the development notes (Cell 5).
   If it must change, change `configs/c2.yaml` and use a new `RUN` folder before any test run.
   When the cap cuts an output, its unfinished last line is dropped in every mode.
6. **Parsing**: code-shaped strings are read anywhere in a line, as models write `Gout (M10.0)`.
7. **First line of output**: the tree also accepts the code with a leading space token, because
   some chat formats start a reply that way. Later lines use the line-break form only.
8. **Prompt**: Appendix B with "and nothing else" added, as section 4.2 states.
9. **Table VI, first row** counts only notes with at least one valid D0 code.
10. **H1** compares the pooled D0 Invalid Code Rate of 6-7 and 3-4 character notes. **H4** compares
    total correct codes gained.
11. If the Micro-F1 interval lies above zero but Holm p is 0.05 or more, the verdict is "no
    measurable gain".
