"""Tests for the figure script.

`17_figures.py` reads the sweep tables and the per-run reports rather than
carrying transcribed numbers, because the first version of it did carry them
and put the second corpus's four-class bound on the primary corpus's panel.
What these tests protect is the part that parsing cannot: that the parsers
still match the files' layout, that each figure's points agree with the
analysis write-up they illustrate, and that the two statistics printed on
figure 1 are the ones in `measured_n8.md`.

Skipped where the result files are absent, as they are in a checkout that has
not fetched them.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "17_figures.py"
_RESULTS = REPO_ROOT / "results" / "ceiling_sweep_20261030"
ANALYSIS = _RESULTS / "measured_n8.md"
EXTERNAL = _RESULTS / "external_measured.md"
UNCAPPED = _RESULTS / "uncapped_measured.md"


def load_script():
    spec = importlib.util.spec_from_file_location("figures", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def figures():
    pytest.importorskip("matplotlib")
    return load_script()


@pytest.fixture(scope="module")
def data(figures):
    for path in figures.SWEEPS.values():
        if not path.is_file():
            pytest.skip(f"{path.name} not present")
    return figures.load()


class TestParsing:
    """The sweep tables and reports are machine-generated, so a parser that
    stops matching means their format changed and every figure is stale."""

    def test_every_sweep_yields_all_eleven_thresholds(self, data):
        for name, sweep in data["sweeps"].items():
            assert sorted(sweep) == [30, 35, 40, 45, 50, 55, 60, 65, 70, 75,
                                     80], name

    def test_the_rebalanced_table_is_not_read_as_thresholds(self, data):
        """Each sweep file holds three tables and only the first is the
        natural-balance threshold sweep. Reading on into the second would
        silently overwrite every bound with its rebalanced counterpart."""
        # The second corpus at 30 C reads +0.105% natural and +0.178% rebalanced.
        assert data["sweeps"]["external"][30][0] == pytest.approx(0.105)

    def test_the_four_class_bound_comes_from_the_primary_corpus(self, data):
        """The bug this file exists for: the external corpus's four-class row
        is +0.425% and the primary corpus's is +0.374%."""
        (corpus_wide, _), _ = data["c4"]
        assert corpus_wide == pytest.approx(0.374)

    def test_every_run_has_both_splits(self, data):
        for config, runs in data["gains"].items():
            for edge, splits in runs.items():
                assert set(splits) == {"val", "test"}, f"{config} {edge}"

    def test_error_bars_are_smaller_than_the_gains(self, data):
        """Gate 2 requires z >= 3, so one sigma is at most a third of the
        gain. An error bar larger than that means gain and z were paired from
        different runs."""
        for config, runs in data["gains"].items():
            for edge, splits in runs.items():
                for split, (gain, sigma) in splits.items():
                    assert 0 < sigma <= gain / 3 + 1e-9, \
                        f"{config} {edge} {split}"


class TestAgreementWithTheWriteUp:
    """Each figure illustrates one analysis file; if they disagree, the figure
    is the one a reader believes."""

    @pytest.mark.parametrize(
        "config,col,rho,pval,source",
        [
            ("primary", 0, 0.381, 0.180, ANALYSIS),
            ("primary", 1, 0.714, 0.029, ANALYSIS),
            ("external", 0, 0.900, 0.042, EXTERNAL),
            ("external", 1, 1.000, 0.008, EXTERNAL),
            ("uncapped", 0, 0.000, 0.542, UNCAPPED),
            ("uncapped", 1, 0.200, 0.458, UNCAPPED),
        ],
    )
    def test_figure_one_computes_the_published_correlations(
        self, figures, data, config, col, rho, pval, source
    ):
        """Figure 1 computes its own Spearman from the points it plots, so the
        figure cannot show one number while the text states another. These
        expected values are the ones the analysis files report; the next test
        checks they are still in those files."""
        gains = data["gains"][config]
        bounds = data["bounds"][config]
        edges = sorted(gains)
        xs = [bounds[e][col] for e in edges]
        ys = [gains[e]["val"][0] for e in edges]
        got_rho, got_p = figures.exact_p(xs, ys)
        assert got_rho == pytest.approx(rho, abs=5e-4)
        assert got_p == pytest.approx(pval, abs=5e-4)

    @pytest.mark.parametrize(
        "path,needles",
        [
            (ANALYSIS, ("+0.381", "+0.714")),
            (EXTERNAL, ("+0.900", "+1.000")),
            (UNCAPPED, ("+0.000", "+0.200")),
        ],
    )
    def test_the_analysis_files_still_report_them(self, path, needles):
        if not path.is_file():
            pytest.skip(f"{path.name} not present")
            return
        text = path.read_text()
        for needle in needles:
            assert needle in text, f"{needle} missing from {path.name}"

    @pytest.mark.parametrize(
        "config,edge,expected",
        [("primary", 50, 0.296), ("primary", 30, 0.037),
         ("external", 65, 0.449), ("external", 30, 0.110),
         ("small", 55, 0.200),
         # The pre-registered primary comparison of section 5.2d: 35 C must
         # come out below 60 C, which is the result the paper turns on.
         ("uncapped", 35, 0.065), ("uncapped", 60, 0.148)],
    )
    def test_headline_gains(self, data, config, edge, expected):
        """The measured optima and cold ends, which the text quotes."""
        assert data["gains"][config][edge]["val"][0] == pytest.approx(expected)

    def test_progen2_small_reuses_the_primary_corpus_bounds(self, data):
        """Only the backbone changed, so a separate bound would be wrong."""
        assert data["bounds"]["small"] is data["bounds"]["primary"]


class TestRendering:
    def test_all_three_figures_render(self, figures, data, tmp_path):
        figures._style()
        written = [fn(data, tmp_path, "png")
                   for fn in (figures.figure1, figures.figure2,
                              figures.figure3)]
        assert len(written) == 3
        for path in written:
            assert path.is_file() and path.stat().st_size > 10_000


class TestGranularityPanel:
    """Figure 4 carries sections 5.2e, 5.2f and 5.2g. The rank correlations it
    prints are computed from the points it plots, so what needs protecting is
    that those points are the ones the write-ups measured."""

    def test_every_series_has_all_four_granularities(self, data):
        for cfg, series in data["gran"].items():
            assert sorted(series) == [2, 4, 6, 9], cfg

    def test_bounds_rise_with_granularity(self, data):
        # Mutual information cannot fall under refinement, so a series whose
        # bound is not monotone in k means the wrong rows were read.
        for cfg, series in data["gran"].items():
            bounds = [series[k][0] for k in (2, 4, 6, 9)]
            assert bounds == sorted(bounds), (cfg, bounds)

    def test_the_printed_correlations_match_the_write_ups(self, data, figures):
        expected = {
            "primary": (1.000, 0.042),    # results/granularity_20261103
            "external": (1.000, 0.042),   # results/granularity_20261109
            "uncapped": (0.200, 0.458),   # results/granularity_20261110
        }
        for cfg, (want_rho, want_p) in expected.items():
            series = data["gran"][cfg]
            ks = sorted(series)
            rho, p = figures.exact_p(
                [series[k][0] for k in ks],
                [series[k][1]["test"][0] for k in ks],
            )
            assert rho == pytest.approx(want_rho, abs=5e-4), cfg
            assert p == pytest.approx(want_p, abs=5e-4), cfg

    def test_the_primary_corpus_k9_gain_is_the_measured_one(self, data):
        assert data["gran"]["primary"][9][1]["test"][0] == pytest.approx(0.273)


class TestCutNotCountPanel:
    """Figure 5 carries sections 5.2h, 5.2i and 6.2. Its grouping is each run's
    own top edge, so the test that matters is that the two groups separate on
    gain while overlapping on the bound -- which is the figure's whole claim."""

    def test_all_eight_uncapped_runs_are_present(self, data):
        assert len(data["uncapped_runs"]) == 8

    def test_the_groups_do_not_overlap_in_measured_gain(self, data, figures):
        runs = data["uncapped_runs"]
        holds = [v[3]["test"][0] for v in runs.values() if v[1] <= figures.MODE_C]
        above = [v[3]["test"][0] for v in runs.values() if v[1] > figures.MODE_C]
        assert len(holds) == 3 and len(above) == 5
        assert max(holds) < min(above)
        assert min(above) - max(holds) == pytest.approx(0.085, abs=5e-4)

    def test_the_groups_do_overlap_in_bound(self, data, figures):
        # gplc_match (k=4, bound +0.2550%) against gext_k6 (k=6, +0.2566%):
        # section 5.2h's matched-bound pair, and the reason the bound cannot
        # be what separates the groups.
        runs = data["uncapped_runs"]
        holds = [v[2] for v in runs.values() if v[1] <= figures.MODE_C]
        above = [v[2] for v in runs.values() if v[1] > figures.MODE_C]
        assert min(above) < max(holds)

    def test_the_cut_outranks_both_the_count_and_the_bound(self, data, figures):
        """The claim figure 5 is allowed to make, and no more.

        An earlier version of this test asserted that k does not order the
        runs within either group. That is false -- it orders the cut-bearing
        five at +0.872, which is section 5.2h's interaction -- and the draft
        said so until 2026-12-07. What survives is a comparison of three
        predictors over the same eight runs, which is what the figure shows.
        """
        runs = data["uncapped_runs"]
        gains = [v[3]["test"][0] for v in runs.values()]
        has_cut = [1 if v[1] > figures.MODE_C else 0 for v in runs.values()]
        counts = [v[0] for v in runs.values()]
        bounds = [v[2] for v in runs.values()]

        rho_cut = figures.spearman(has_cut, gains)
        rho_k = figures.spearman(counts, gains)
        rho_bound = figures.spearman(bounds, gains)
        assert rho_cut == pytest.approx(0.845, abs=5e-3)
        assert rho_k == pytest.approx(0.687, abs=5e-3)
        assert rho_bound == pytest.approx(0.810, abs=5e-3)
        assert rho_cut > rho_bound > rho_k

    def test_class_count_anti_orders_the_mode_dominated_group(self, data, figures):
        runs = data["uncapped_runs"]
        sel = sorted((v[0], v[3]["test"][0]) for v in runs.values()
                     if v[1] <= figures.MODE_C)
        assert figures.spearman([k for k, _ in sel],
                                [g for _, g in sel]) == pytest.approx(-1.0)

    def test_four_classes_with_the_cut_beat_six_without_it(self, data):
        runs = data["uncapped_runs"]
        with_cut = runs["gplc_match"][3]["test"][0]      # k=4, edge 38
        without = runs["gext_k6"][3]["test"][0]          # k=6, edge 37
        assert runs["gplc_match"][0] < runs["gext_k6"][0]
        assert with_cut > 2.5 * without
