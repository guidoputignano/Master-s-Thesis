"""Tests of conditioning.supporting: the stored supporting numbers are reproduced by the repository code.

Fast (no refits): the leave-out polish is checked only for consistency of what it stored.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from conditioning import bill as B
from conditioning import calibrate as C
from conditioning import design as D
from conditioning import model as M
from conditioning import supporting as S

RES = Path(__file__).resolve().parents[1] / "results" / "conditioning"
REL = 2e-5          # design.write keeps 6 significant digits

# Keys of supporting.json that the paper quotes (the provenance map of the paper's numbers).
PAPER_BILL_DRIVERS = {
    "recruitment kappa (-> 0)":
        ["stef22_8", "stef22_8_to_1.4", "rob14_coc_flat_5"],
    "lag of the across drive t_p (-> 0)":
        ["stef22_8", "stef22_1.4", "rob14_coc_flat_5"],
    "COC ordering factor f_coc (-> 1)":
        ["rob14_coc_flat_6", "rob14_coc_flat_8", "rob14_coc_flat_4", "wu21_fig5_flat"],
    "fast collapse route (k_f, J*, t_J) and the PP1 rule":
        ["stef22_8_to_1.4_pp1", "stef22_8_to_1.4", "stef22_gradual"],
    "PP1 rule (PP1 does not hold J = 0)":
        ["stef22_8_to_1.4_pp1", "stef22_8_to_1.4"],
    "slow collapse route (k_s, eps)":
        ["stef22_gradual"],
    "growth of the slow collapse (eps + X -> first order)":
        ["stef22_gradual"],
    "excess-shear damage (k_l, L, Delta_g, D_c) and the (1 - M) rule; stripping gets its own threshold":
        ["rob14_coc_par_10", "rob14_coc_flat_8", "rob14_coc_flat_6", "wu21_fig5_flat"],
    "grating rise of the damage limit Delta_g (-> 0)":
        ["rob14_coc_par_8", "wu21_fig5_flat"],
    "stripping k_t (-> 0)":
        ["rob14_coc_flat_8", "rob14_coc_perp_10"],
    "rule (1 - M): damage only on cells not ordered as demanded":
        ["rob14_coc_perp_10", "rob14_coc_par_10"],
    "cell loss per collapse k_r (-> 0)":
        ["rob14_coc_par_6"],
    "contact guidance of damaged cells on gratings (D_c)":
        ["rob14_coc_par_10"],
}
PAPER_KEYS = [
    "bill_drivers/across angle on gratings = flat across angle (no mirror rule)/by_experiment/value",
    "bill_drivers/contact guidance: linear weight D with a finite rate (k_cg replaces D_c)/by_experiment/value",
    "bill_drivers/one stripping threshold for all surfaces instead of the surface's damage limit/by_experiment/value",
    "switch_drivers/1.4-4/by_experiment/value/rob14_coc_flat_5",
    "switch_drivers/1.4-4/by_experiment/value/rob14_coc_flat_4",
    "switch_drivers/1.4-4/dchi2/value",
    "switch_drivers/1.4-4/by_experiment/value",
    "static_prefix/8/J/value",
    "static_prefix/12/J/value",
    "static_prefix/16/J/value",
    "leave_out_near_optimum/gradual drop (Fig. S5)/lowered_by/value",
    "leave_out_near_optimum/gradual drop (Fig. S5)/passed_after/value",
    "leave_out_near_optimum",
    "slow_ramp/fires_point/value",
    "half_order/across_fraction/leave_out_refit_h/value",
    "half_order/across_fraction/all_data_fit_h/value",
    "half_order/across_fraction/difference_h/value",
    "half_order/leave_out_J_star/value",
    "recomputations/residuals/silicone_rms_z_range/value/0",
    "recomputations/residuals/silicone_rms_z_range/value/1",
    "recomputations/residuals/by_source/value/Robotti flat/rms_z",
    "recomputations/residuals/by_source/value/Robotti gratings/rms_z",
    "recomputations/residuals/robotti_chi2/value",
    "recomputations/residuals/values_beyond_2_sigma/n",
    "recomputations/residuals/values_beyond_2_sigma/value",
    "recomputations/residuals/values_beyond_2_sigma/n_beyond_3",
    "recomputations/residuals/ln_n/value",
    "recomputations/leave_out_gradual/rms_z/value",
    "recomputations/leave_out_gradual/trace_sigma_deg/value/0",
    "recomputations/leave_out_gradual/n_values/value",
    "recomputations/leave_out_gradual/max_abs_z/value",
    "recomputations/leave_out_gradual/trace_at_or_above_75/value/0",
    "recomputations/leave_out_gradual/trace_at_or_above_75/value/1",
    "recomputations/calibrated_range_silicone/value/0",
    "recomputations/design_map/gain_over_step/value/6.5",
    "recomputations/design_map/gain_over_step/value/8",
    "recomputations/design_map/grid_refinement/value/n_changed",
    "recomputations/design_map/grid_refinement/value/n",
    "recomputations/design_map/grid_refinement/value/max_abs_dJ_best",
    "recomputations/design_map/grid_refinement/value/max_abs_dJ_chosen",
    "recomputations/design_map/use_window/value/n_changed",
    "recomputations/design_map/use_window/value/n",
    "recomputations/design_map/grid_refinement/value/changed",
    "recomputations/design_map/use_window/value/changed",
    "recomputations/experiment/tau_x_lowest_quarter/value/J_of_other_choice",
    "recomputations/experiment/tau_x_lowest_quarter/value/J_own_choice",
    "recomputations/experiment/tau_x_highest_quarter/value/J_of_other_choice",
    "recomputations/experiment/cells_removed_during_use/value/chosen design",
    "recomputations/experiment/cells_removed_during_use/value/step",
    "recomputations/experiment/repeats_8pa/value/2/n_needed_recomputed",
    "recomputations/experiment/repeats_8pa/value/3/n_needed_recomputed",
    "recomputations/experiment/repeats_8pa/value/7/n_needed_recomputed",
    "recomputations/repeats_rule/power_of_rule/value",
    "recomputations/repeats_rule/ratio_80_power_to_rule/value",
    "recomputations/closed_loop/experiment: 8 Pa, T_c 8 h, k = 1/replan_beats_oracle/value/n",
    "recomputations/closed_loop/experiment: 8 Pa, T_c 8 h, k = 1/replan_beats_oracle/value/max",
    "recomputations/closed_loop/map: 5.5 Pa, T_c 8 h, k = 1/tau_x_sd_over_prior/value",
    "recomputations/closed_loop/map: 5.5 Pa, T_c 8 h, k = 5/tau_x_sd_over_prior/value",
    "recomputations/closed_loop/map: 5.5 Pa, T_c 8 h, k = 1/correct_side/value",
    "recomputations/closed_loop/map: 5.5 Pa, T_c 8 h, k = 1/plants_at_or_above_target/value",
    "recomputations/closed_loop/map: 5.5 Pa, T_c 8 h, k = 5/correct_side/value",
    "recomputations/closed_loop/map: 5.5 Pa, T_c 8 h, k = 5/plants_at_or_above_target/value",
    "recomputations/closed_loop/map: 5.5 Pa, T_c 8 h, k = 1/gain_closed_minus_replan_at_or_above/value",
    "recomputations/closed_loop/map: 5.5 Pa, T_c 8 h, k = 5/gain_closed_minus_replan_at_or_above/value",
    "recomputations/closed_loop/map: 5.5 Pa, T_c 8 h, k = 1/gain_closed_minus_replan_below/value",
    "recomputations/closed_loop/map: 5.5 Pa, T_c 8 h, k = 5/final_lowering_at_or_above/value",
    "recomputations/closed_loop/map: 5.5 Pa, T_c 8 h, k = 1/final_lowering_at_or_above/value",
    "recomputations/closed_loop/map: 5.5 Pa, T_c 8 h, k = 1/tau_x_sd_ratio_per_decision/value",
    "recomputations/closed_loop/map: 5.5 Pa, T_c 8 h, k = 5/tau_x_sd_ratio_per_decision/value",
    "recomputations/closed_loop/angle_offset/pipeline_deg/value",
    "recomputations/closed_loop/angle_offset/offset_deg/value",
    "recomputations/closed_loop/angle_offset/in_sd_one_field/value",
    "recomputations/closed_loop/angle_offset/in_sd_five_fields/value",
    "recomputations/device/8.0/q_difference/value/4.75",
    "recomputations/device/8.0/q_difference/value/5",
    "recomputations/device/8.0/chamber_ahead_Pa/value",
    "recomputations/device/8.0/operating_flow_ahead_Pa/value/0",
    "recomputations/device/8.0/q_difference/value/5.25",
    "recomputations/device/8.0/q_difference/value/6",
    "recomputations/device/8.0/q_difference/value/8",
    "recomputations/device/8.0/max/value",
    "recomputations/device/8.0/min/value",
    "recomputations/device/12.0/min/value",
    "recomputations/device/12.0/max/value",
    "recomputations/device/16.0/min/value",
    "recomputations/device/16.0/max/value",
]


def stored():
    p = RES / "supporting.json"
    if not p.exists():
        pytest.skip("results/conditioning/supporting.json not written yet (python -m conditioning.supporting)")
    return json.load(open(p))


def _get(d, path):
    for k in path:
        d = d[int(k)] if isinstance(d, list) else d[k]
    return d


def _close(a, b):
    return a == pytest.approx(b, rel=REL, abs=1e-6)


def _same(a, b):
    """Equal up to the 6 significant digits that design.write keeps, through nested lists and dicts."""
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and _close(b, a)
    return a == b


def test_supporting_holds_every_key_the_paper_quotes():
    s = stored()
    for name, protocols in PAPER_BILL_DRIVERS.items():
        by = s["bill_drivers"][name]["by_experiment"]["value"]
        assert list(by)[:len(protocols)] == protocols, name
    for k in PAPER_KEYS:
        _get(s, k.split("/"))


def test_every_entry_says_what_it_is():
    def walk(d, path=()):
        if isinstance(d, dict):
            if "value" in d:
                assert isinstance(d.get("what"), str) and d["what"], path
                return
            for k, v in d.items():
                walk(v, path + (k,))
    s = stored()
    for g in S.GROUPS:
        walk(s[g], (g,))


def test_bill_drivers_of_one_term_are_reproduced_from_bill_json():
    b = json.load(open(RES / "bill.json"))
    name = "recruitment kappa (-> 0)"
    t = b["tests"][name]
    pb0 = C.get_problem(dict(flags={}))
    z0 = pb0.residuals(B.extend(np.array(b["base"]["theta"], float)))
    pb = C.get_problem(dict(flags=t["flags"]))
    z = pb.residuals(np.array([t["theta"][n] for n in B.NAMES], float))
    by = S.z2_rise(pb0.obs, z0, z)
    assert float(z @ z - z0 @ z0) == pytest.approx(t["dchi2"], abs=1e-3)
    assert sum(by.values()) == pytest.approx(t["dchi2"], abs=1e-3)
    s = stored()["bill_drivers"][name]["by_experiment"]["value"]
    assert list(s)[:4] == list(by)[:4]
    for p in list(by)[:4]:
        assert _close(s[p], by[p])


def test_all_bill_and_switch_drivers_match_the_stored_values():
    s = stored()
    for grp, fresh in (("bill_drivers", S.bill_drivers()), ("switch_drivers", S.switch_drivers())):
        for name, e in fresh.items():
            if not isinstance(e, dict) or "by_experiment" not in e:
                continue
            assert _close(e["dchi2"]["value"], e["dchi2"]["stored"]), name
            old = s[grp][name]["by_experiment"]["value"]
            for p, v in e["by_experiment"]["value"].items():
                assert _close(old[p], v), (name, p)


def test_junction_transient_matches_the_kernel_record():
    th, _ = D.load_point()
    sh = D.shear_paths([D.Path("ramp", d=4.0)], 8.0, 6.0)[0]
    J = S.junction_transient(sh, th[[M.IDX["t_J"]]])
    rec = M.batch(sh[None], th[None], "silicone_flat", None, np.arange(1, len(sh) + 1), ("J",), M.M_SUB, np.float64,
                  1)["J"][0]
    assert np.max(np.abs(rec[0] - J[:, -1, 0])) < 1e-9


def test_static_prefix_half_order_and_slow_ramp_are_reproduced():
    s = stored()
    sp = S.static_prefix(threads=1)
    for Tc in ("8", "12", "16"):
        assert _close(sp[Tc]["J"]["value"], s["static_prefix"][Tc]["J"]["value"])
    ho = S.half_order()
    for k in ("all_data_fit_h", "leave_out_refit_h", "difference_h"):
        assert _close(ho["across_fraction"][k]["value"], s["half_order"]["across_fraction"][k]["value"])
    sr = S.slow_ramp(threads=1)
    assert sr["fires_point"]["value"] is False and s["slow_ramp"]["fires_point"]["value"] is False
    assert _close(sr["max_J_point"]["value"], s["slow_ramp"]["max_J_point"]["value"])
    assert sr["n_draws_firing"]["value"] == s["slow_ramp"]["n_draws_firing"]["value"]


def test_recomputations_are_reproduced():
    s = stored()["recomputations"]
    r = json.loads(json.dumps(S.recomputations()))
    for k in PAPER_KEYS:
        p = k.split("/")
        if p[0] != "recomputations":
            continue
        assert _same(_get(r, p[1:]), _get(s, p[1:])), k
    assert r["kernel_crosscheck"]["max_relative_difference"]["value"] < 1e-12


def test_stored_leave_out_polish_is_consistent():
    s = stored()["leave_out_near_optimum"]
    cal = json.load(open(RES / "calibration.json"))
    assert set(s) == set(C.LEAVE_OUT)
    for g, e in s.items():
        assert _close(e["stored_retained_chi2"]["value"], cal["leave_out"][g]["retained_refit"])
        assert e["polished_retained_chi2"]["value"] <= e["stored_retained_chi2"]["value"] + 1e-9
        assert e["lowered_by"]["value"] == pytest.approx(        # each chi2 kept to 6 significant digits
            e["stored_retained_chi2"]["value"] - e["polished_retained_chi2"]["value"], abs=1.5e-3)
        h = e["polish_history"]["value"]
        assert all(b <= a + 1e-9 for a, b in zip(h, h[1:]))
        assert e["passed_after"]["value"] == (e["left_out_rms_z_after"]["value"] <= 2.0)


NEW_KEYS = [
    "switch_silicone/full_fit/silicone_sum/value",
    "switch_silicone/largest_abs_silicone_sum/value",
    "interval_weights/cases/value/log_uniform, T birge/weights/1.4-4",
    "interval_weights/cases/value/uniform, T T1/weights/1.4-4",
    "leave_out_chi2/switch_held/value/gradual drop (Fig. S5)/p",
    "leave_out_chi2/fail_at_5pct_birge/value",
    "switch_value/at_text_levels/value/4.5",
    "switch_value/at_text_levels/value/5.5",
    "switch_value/both_text_levels/value",
    "smooth_switch/q_8pa/value/design",
    "onset_timing/onset/value/8 Pa, across (C)/rise_0.1_to_0.9_point_h",
    "onset_timing/wu_flat/R_lost_before_drop_share/value",
]


def test_fix_round_groups_are_stored_and_reproduced():
    s = stored()
    for k in NEW_KEYS:
        _get(s, k.split("/"))
    for g, fn in (("switch_silicone", S.switch_silicone), ("interval_weights", S.interval_weights),
                  ("leave_out_chi2", S.leave_out_chi2), ("smooth_switch", S.smooth_switch)):
        fresh = json.loads(json.dumps(fn(), default=float))
        assert _same(fresh, s[g]), g
    iw = s["interval_weights"]
    assert iw["reproduces_stored"]["value"] is True
    # the silicone experiments hardly see where the switch is: every sum is small against the interval costs
    sil = s["switch_silicone"]
    assert sil["largest_abs_silicone_sum"]["value"] < 0.25 * sil["full_fit"]["total"]["value"]


def test_switch_value_is_consistent():
    v = stored()["switch_value"]
    rows = v["rows"]["value"]
    present = v["present"]["value"]
    assert all(r["value"] >= -1e-9 for r in rows)                    # information never lowers the expected q
    assert all(r["q_after"] <= v["perfect_information"]["value"] + 1e-9 for r in rows)
    assert v["both_text_levels"]["value"] >= max(v["at_text_levels"]["value"].values()) - 1e-9
    dc = json.load(open(RES / "design_checks.json"))
    assert present == pytest.approx(dc["summary"]["check_B"]["all_intervals"]["8"]["at_8_Pa"]["J"], rel=1e-5)


def test_literature_constants_reproduce_the_candidate_rows():
    """The transferred constants of the literature-form model (row e1) and the activation of row g1 follow from the
    published orientations and junction recovery that Note S3 names."""
    from candidates import row_g1
    s = json.load(open(RES / S.NAME))
    fresh = json.loads(json.dumps(S.literature_constants(), default=float))
    assert _same(fresh, s["literature_constants"])
    ls = fresh["least_squares"]["value"]
    assert abs(ls["tau50"] - row_g1.ACT_O[0]) < 1e-3 and abs(ls["n"] - row_g1.ACT_O[1]) < 1e-3
    tp = fresh["two_point"]["value"]
    assert round(tp["tau50"], 2) == 0.51 and abs(tp["n"] - 4.5) < 0.1
    assert abs(fresh["healing_rate"]["value"] - 1 / 12) < 1e-3
