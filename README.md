# Vocabulary-constrained decoding for LLM ICD-10-CM coding

Code for the paper *Vocabulary-Constrained Decoding for LLM-Based ICD-10 Coding: Eliminating
Invalid Codes Without Retraining*. It runs six ways of handling codes that do not exist
(D0 free, D1 delete, D2 rule repair, D3 re-ask, D4 constrained greedy, D5 constrained beam)
with Qwen2.5-7B-Instruct, BioMistral-7B and Gemma-2-9B-it, and writes every table, the figure and the in-text
numbers. It uses no result of any other study.

## Run it

Runs on Kaggle with `notebooks/c2_kaggle.ipynb`. Two models run at the same time, one per GPU.

Needed once:
- the licence accepted on the [Gemma-2 page](https://huggingface.co/google/gemma-2-9b-it);
- a Kaggle secret `HF_TOKEN` (Add-ons > Secrets) from the same Hugging Face account;
- a phone-verified Kaggle account (needed for GPU and Internet).

1. Kaggle > Create > Notebook > File > Import notebook > `notebooks/c2_kaggle.ipynb`.
2. Settings: Accelerator **GPU T4 x2**, Internet **on**; attach the `HF_TOKEN` secret.
3. Cell 1 already points `REPO` at this repository; change it only for a fork.
4. Run Cells 1-5 interactively. Cell 3: no failed and no skipped test, every tree `tests PASSED`.
   Cell 4: `SELFCHECK PASSED` for every model and the hour estimate. Cell 5: few outputs hit the
   token cap (decision 5 below).
5. **Save Version > Save & Run All (Commit)**. The browser can be closed. Generation stops
   cleanly after `MAX_MINUTES` (600) and the output folder `c2_run01` is saved.
6. If Cell 6 printed `STOPPED AT TIME LIMIT`: Add Input > Your Work > this notebook's output,
   then commit again. Cell 2 restores the earlier outputs and the run continues.
7. Results: the notebook's Output tab, `c2_run01/reports/`.

Tests (no GPU): `python -m pytest -q`

## Version 2: few-shot prompting, five models

`configs/c2_v2.yaml` keeps the data, decoding and statistics settings of `configs/c2.yaml` and
changes two things:

* **Prompting:** few-shot, as in the authors' prompting study. 15 worked examples are fixed
  once by seed and are the same for every note; they come from the development split of the
  same test set, so no test note is shown as an example. BioMistral, trained on 2,048-token
  inputs, gets the first 8 of the same examples. The IDs are written to
  `RUN/examples_<model>_<set>.json`. The examples are added to the coding prompt (D0, D4, D5);
  the re-ask prompt (D3) is unchanged. Zero-shot runs keep their version-1 fingerprints.
* **Models, in run and table order:** Gemma-2-9B-it, BioMistral-7B, Qwen2.5-7B-Instruct,
  Llama3-Med42-8B, Llama-3.1-Nemotron-Nano-8B (reasoning off with its documented system line
  "detailed thinking off"). Holm is then over 25 p-values.
* **D5 memory (T4):** with the few-shot prompts (about 2,000 to 2,600 tokens) and 4 beams, the
  attention of the whole prompt did not fit on a 15 GB T4 (run 1 and 2: out of memory on the
  standard set). From run 3, D5 attends the prompt in blocks of 512 query rows
  (`decoding.prefill_chunk`). Each row sees the same keys and causal mask, so the attention is
  the same; `tests/test_chunked_prefill.py` checks that logits and beam outputs are unchanged.
  Stress-set D5 and BioMistral's standard-set D5 had already finished without chunking.
  Modes run in the order D0, D4, D3, D5.

Kaggle: import `notebooks/c2_v2_kaggle.ipynb`, set GPU T4 x2, Internet on and the `HF_TOKEN`
secret, then *Save Version > Save & Run All (Commit)*. Each GPU takes the next free model.
After every finished model the tables and `c2_v2.zip` are rebuilt, so finished models are
never lost; generation stops after 11 h and a final analysis writes the zip.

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
5. **Token cap**: 200 new tokens for all modes, to be confirmed on the development notes (notebook Cell 5).
   If it must change, change `configs/c2.yaml` and use a new `RUN` folder before any test run.
   When the cap cuts an output, its unfinished last code (after the last line break or comma)
   is dropped in every mode.
6. **Parsing**: code-shaped strings are read anywhere in a line, as models write `Gout (M10.0)`.
7. **Separators (deviation from section 3.2)**: after a complete code the tree allows a line
   break, a **comma**, or the end token. With a line break only, BioMistral wrote one code per
   note on the development notes (20 codes for 20 notes; its free output lists codes as
   `J18.9, E86.0, ...`), so recall would have measured the separator, not the constraint.
   Suggested sentence for 3.2: "At the end of a code only a line break, a comma or the
   end-of-sequence token is allowed." Outputs made with the line-break-only tree carry an older
   tree version in their fingerprint and are refused.
8. **Spellings**: the first code, and a code after a comma, may start with a leading-space
   token ("J18.9, E86.0"); after a line break only the line-break form is allowed.
9. **Prompt**: Appendix B with "and nothing else" added, as section 4.2 states.
10. **Table VI, first row** counts only notes with at least one valid D0 code.
11. **H1** compares the pooled D0 Invalid Code Rate of 6-7 and 3-4 character notes. **H4** compares
    total correct codes gained.
12. **Models**: Qwen2.5-7B-Instruct, BioMistral-7B and Gemma-2-9B-it. The draft's LLaMA-3-8B-Instruct
    was replaced by Qwen2.5 and Gemma-2 was added. Gemma-2 computes in bfloat16, as it is
    numerically unstable in float16; the others use float16. Holm adjusts 15 p-values
    (5 hypotheses x 3 models).
13. If the Micro-F1 interval lies above zero but Holm p is 0.05 or more, the verdict is "no
    measurable gain".
