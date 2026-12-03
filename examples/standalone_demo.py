# -*- coding: utf-8 -*-
"""A small furnished club, run with the public API (usage: python3 examples/standalone_demo.py [out_dir])."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import auralis  # noqa: E402
from auralis.engine import add_box, make_shoebox, make_test_signal, write_wav  # noqa: E402


def build_club():
    """The club as an engine scene: a brick room with a bar, a curtain and a table."""
    scene = make_shoebox((12.0, 8.0, 4.0),
                         wall_material="brick",
                         floor_material="parquet",
                         ceiling_material="acoustic_tile")
    scene = add_box(scene, (3.0, 1.0, 1.1), (7.5, 0.5, 0.0),
                    "concrete", "bar")
    scene = add_box(scene, (0.1, 5.0, 3.2), (0.6, 1.5, 0.0),
                    "curtain_heavy", "curtain")
    scene = add_box(scene, (1.2, 1.2, 0.9), (3.0, 5.8, 0.0),
                    "wood_panel", "table")
    return scene


MATERIALS = {"walls": "brick", "floor": "parquet", "ceiling": "acoustic_tile",
             "bar": "concrete", "curtain": "curtain_heavy", "table": "wood_panel"}


def club_room():
    """The club as an auralis.Room: one layer per material of build_club."""
    scene = build_club()
    tri = scene.tri_verts.astype(np.float64)
    faces = np.arange(3 * len(tri)).reshape(-1, 3)
    return auralis.Room(tri.reshape(-1, 3), faces, scene.tri_mat, scene.mat_names,
                        materials={n: MATERIALS[n] for n in scene.mat_names}, name="club")


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "demo_out"
    os.makedirs(out_dir, exist_ok=True)

    room = club_room()
    print(room)
    stage = auralis.Source((10.0, 4.0, 2.2), name="stage")
    listener = auralis.Receiver((3.5, 4.0, 1.7), name="listener")   # faces the stage (+X)

    sim = auralis.Simulation(room, [stage], [listener], mode="survey",
                             temperature_c=21.0, humidity_percent=45.0, seed=2026)
    results = sim.run()
    results.save(out_dir)
    pair = results["stage", "listener"]
    print(pair.table(["T30", "EDT", "C80", "D50", "G_db", "STI"]))

    for kind in ("clicks", "speechish", "noise_bursts"):
        dry = make_test_signal(pair.fs, kind, duration=4.0)
        write_wav(os.path.join(out_dir, "dry_%s.wav" % kind), dry, pair.fs)
        path = os.path.join(out_dir, "auralized_%s.wav" % kind)
        pair.auralize(dry, path=path)
        print("Auralization '%s' -> %s" % (kind, path))

    print("\nDone. Listen to dry_*.wav, then auralized_*.wav, with headphones.")


if __name__ == "__main__":
    main()
