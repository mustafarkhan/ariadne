"""Test environments for the campaign, modelled on the conditions robots met in real incidents.

These are procedural stand-ins, not reconstructions: each one sets tunnel shape, visibility,
traction and sensor stress to match what public accounts describe. Sources are listed in
docs/TEST_CAMPAIGN.md. Navigation only: none of these scenarios involve targeting.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Environment:
    name: str
    inspired_by: str
    world: dict = field(default_factory=dict)  # make_tunnel kwargs
    conditions: tuple = ("lit",)  # camera conditions (only matter for runs with VO)
    slip_extra_sigma: float = 0.0  # per-run forward slip, 1-sigma (mud, water, rubble)
    slip_burst: tuple | None = None  # (start_m, length_m, extra) wheel spin episode
    gyro_bias_walk_mult: float = 1.0
    notes: str = ""


ENVIRONMENTS: dict[str, Environment] = {
    e.name: e
    for e in [
        Environment(
            "service_tunnel",
            "Generic utility or service tunnel (baseline)",
            dict(width_range=(3.0, 4.5), roughness=0.15, turn_sigma=0.12, sharp_p=0.05),
            ("lit", "dark", "smoke"),
        ),
        Environment(
            "mine_collapse",
            "Mine collapses (Copiapó, Chile 2010; Crandall Canyon, USA 2007): long dark drifts, dust, rubble",
            dict(width_range=(2.8, 4.0), roughness=0.3, turn_sigma=0.15, sharp_p=0.08),
            ("dark", "smoke"),
            slip_extra_sigma=0.04,
            slip_burst=(30.0, 8.0, 0.4),
        ),
        Environment(
            "sewer_pipe",
            "Sewer and storm-drain inspection: narrow, wet, featureless pipe",
            dict(width_range=(1.4, 2.0), roughness=0.03, turn_sigma=0.04, sharp_p=0.01),
            ("dark",),
            slip_extra_sigma=0.05,
        ),
        Environment(
            "pipeline_culvert",
            "Large steel pipeline or culvert: smooth, very narrow, almost straight",
            dict(width_range=(1.3, 1.6), roughness=0.01, turn_sigma=0.02, sharp_p=0.0),
            ("dark",),
            slip_extra_sigma=0.02,
        ),
        Environment(
            "flooded_metro",
            "Flooded metro tunnels (Zhengzhou Line 5, 2021; New York subway after Hurricane Sandy, 2012)",
            dict(width_range=(5.5, 7.5), roughness=0.05, turn_sigma=0.05, sharp_p=0.01),
            ("dark",),
            slip_extra_sigma=0.06,
            slip_burst=(40.0, 15.0, 0.5),
        ),
        Environment(
            "reactor_building",
            "Fukushima Daiichi (2011 onward): debris-strewn corridors, many turns, radiation stresses "
            "electronics, tethered robots lost on cable snags",
            dict(width_range=(1.8, 2.6), roughness=0.2, turn_sigma=0.25, sharp_p=0.15),
            ("dark", "smoke"),
            slip_extra_sigma=0.03,
            gyro_bias_walk_mult=5.0,
            notes="Radiation is modelled only as faster gyro bias drift; image speckle is not modelled.",
        ),
        Environment(
            "earthquake_rubble",
            "Collapsed buildings after earthquakes (Türkiye–Syria 2023, Amatrice 2016): voids, rubble, dust",
            dict(width_range=(1.6, 2.6), roughness=0.35, turn_sigma=0.3, sharp_p=0.15),
            ("dark", "smoke"),
            slip_extra_sigma=0.06,
            slip_burst=(15.0, 6.0, 0.6),
        ),
        Environment(
            "road_tunnel_fire",
            "Road tunnel fires (Mont Blanc 1999, Tauern 1999): wide, long, dense smoke, heat",
            dict(width_range=(7.5, 9.0), roughness=0.05, turn_sigma=0.03, sharp_p=0.0),
            ("smoke",),
            gyro_bias_walk_mult=2.0,
            notes="Heat modelled as faster gyro bias drift.",
        ),
    ]
}
