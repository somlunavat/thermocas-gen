# thermocas-gen

Measuring what a growth-temperature label is worth to a protein language model.

Six recent systems condition protein LMs on growth temperature. None reports how
much its label could have been worth, so no reported gain can be compared across
papers or against the corpus it was obtained on. This repository supplies that
scale and measures against it: a corpus-only envelope from residue/label mutual
information, and GPU runs that differ **only** in how the label is binned —
byte-identical sequences, clusters and splits.

The paper is `paper/draft.md`; every number in it resolves to a file under
`results/`.

**Not claimed:** that any generated sequence is heat-resistant or functional.
There is no wet-lab validation. Growth temperature is an organism-level proxy,
not a measurement of protein stability. AlphaFold and ESMFold are used as a
validity filter on fold plausibility, not as a thermostability assay.

## Terminology

Two different things are called "temperature" here. The code keeps them apart.

| Term | Meaning | Appears as |
| --- | --- | --- |
| growth temperature | the OGT label of the source organism, in °C | `ogt_c`, `temp_bin`, `growth_temp` |
| sampling temperature | the decoding softmax divisor | `sampling_temperature` |

## Pipeline

Each stage writes one artifact the next reads. Evaluation code never imports
training code, so an evaluation result cannot depend on training state.

```
1  data      seeds -> homolog search -> domain filter + OGT label -> cluster + split
2  train     baselines, conditioned LM, conditioning sanity gate
3  generate  sample at target growth temperatures, filter, novelty check
4  evaluate  thermostability scoring, folding, comparison vs natural controls
```

Two gates halt the pipeline when its assumptions fail:

- **Gate 1 (data):** enough homologs per temperature bin.
- **Gate 2 (conditioning):** the correct growth-temperature token must beat a
  shuffled one by `z >= 3` and reach `>= 0.50x` the corpus envelope. Failure
  exits `3` and still writes its reports.

Measurement entry points: `scripts/13_conditioning_ceiling.py` (per-corpus
bound), `scripts/18_label_envelope.py` (native-resolution envelope),
`scripts/15_ceiling_sweep.py` (threshold sweep), `scripts/17_figures.py`
(figures into `paper/figures/`).

## Setup

Local (Apple Silicon, `mps`):

```bash
conda env create -f environment-local.yml
conda activate thermocas
export PYTORCH_ENABLE_MPS_FALLBACK=1
pytest
```

Training and folding run on Modal, so the GPU type and pinned versions live in
`cloud/modal_app.py` rather than in a shell history:

```bash
pip install modal && modal token new
modal run cloud/modal_app.py::check     # GPU, corpus, dry run; costs cents
modal run cloud/modal_app.py::upload    # push the corpus to the volume
modal run cloud/modal_app.py::smoke     # 50 steps; reports peak memory
```

Long runs must be spawned against a **deployed** app, never `modal run` — an
ephemeral app dies with its client, with or without `--detach`:

```bash
modal deploy cloud/modal_app.py                      # once per code change
python3 cloud/launch.py train --max-steps 20000      # returns immediately
python3 cloud/launch.py status --call-id fc-...
python3 cloud/launch.py train --run-name default --resume
```

Checkpoints land in `checkpoints/stage_<x>/<run-name>/`, one directory per run;
sharing one directory makes Lightning accumulate `last-vN.ckpt` that load
cleanly and are indistinguishable from the real one.

Add `--gpu A100-40GB` (or `L4`, `H100`) to any command. `environment-gpu.yml`
builds the same environment on a plain ssh machine.

Every threshold lives in `configs/*.yaml`. Nothing is hard-coded.

## Layout

```
configs/      one yaml per corpus and per stage
data/
  raw/        seeds.fasta (committed); databases and dumps (gitignored)
  processed/  hits.tsv, cas9_labeled.fasta, label_table.csv (gitignored)
  splits/     cluster assignments (committed)
scripts/      numbered pipeline stages, run in order
cloud/        modal_app.py (remote functions), launch.py (spawn a long run)
thermocas/
  model/      tokenizer, dataset, LightningModule, train, generate
  eval/       thermostability scoring, folding, structure metrics, controls
results/      one dated directory per experiment, with its measured findings
paper/        draft.md, workshop.md, figures/
tests/        data-integrity and model-shape tests; leakage test gates training
```

`PROJECT_LOG.md` records database versions and download dates, tool versions,
parameter choices and their reasons, seeds, and GPU hours.

## License

MIT
