# Joining the two bands

## The crossover

The wave band and the geometrical band meet at the transition frequency fc.

- The wave band goes through a low-pass filter at fc.
- The geometrical band goes through a high-pass filter at fc.
- The two filters have zero phase and add up to exactly one. Where both bands
  agree, the sum is unchanged.

Both bands use the same level convention. A direct sound at distance d has an
amplitude of 1/d and arrives after d/c. So they join without a level jump.

For binaural output, the wave band brings its own two ear signals. For
Ambisonics output, the wave band feeds the omnidirectional channel W.

## Choosing fc

In automatic mode, Auralis takes the highest transition frequency that the
compute budget allows, up to 1 kHz. The budget is 40 billion cell updates by
default. The transition never goes below the Schroeder frequency of the room. Below that frequency the
modes are separate, and only a wave solver gets them right.

You can also set fc yourself in Advanced mode.

## Levels: G and SPL

G and SPL need the energy of the response in each octave band. In a hybrid
run they come from two places:

- In the bands the wave band reaches (centre up to 2 fc), the energy has two
  parts. The first is the low-passed wave band. The second is the part of the
  echogram that the high-pass lets through.
- Above, the energy comes from the echogram.

This matters. Far from the walls, the low-frequency energy of a room is lower
than the ray model says for the same decay (the Waterhouse effect, see
{doc}`geometrical-solver`). The wave band includes it. In a bare
6 × 5 × 3 m box, its reverberant energy at 125 Hz was 1.2 to 1.9 dB below
that of the rays for the same decay, against 1.7 dB from the formula. A bare
box also decays more slowly in the wave band than with the rays, and that
raises its level again.

## Parameters

The parameters use the omnidirectional response (the W channel). They are
computed in true octave bands, with the same filters for simulations and for
measurements. See {doc}`../user-guide/results`.

## Results per solver

Auralis keeps the omni response of each band. You can read the parameters of
the hybrid, of the geometrical band over the full range, or of the wave band
alone.

## Equations and references

The crossover, the transition frequency and the level formulas are in part 3
of {doc}`equations`. The Schroeder frequency and the Waterhouse factor are
listed in {ref}`bib-ga`.
