# Binaural output and Ambisonics

## Heads and HRTFs

A head-related transfer function (HRTF) describes how the head, the ears and
the torso filter a sound from one direction. Auralis has two heads:

- **Model.** A spherical head without ears. It gives the time and level
  differences between the ears, but no colour from the ears.
- **FABIAN.** A measured head and torso from TU Berlin (CC BY 4.0). It is the
  head of the BRAS binaural measurements. Its data goes in `data_hrtf/`.

Each reflection gets the HRTF of its direction. Reflections are placed at an
exact fractional delay with a phase ramp, so high frequencies are not lost.

The late reverberation is shaped noise. With a measured head, it gets the
diffuse-field colour of each ear and the diffuse-field coherence between the
ears, both computed from the HRTF set. Below the transition frequency, the
wave band gives two ear signals from probes placed so that they have the same
diffuse-field coherence. {doc}`../validation/binaural` compares binaural
responses simulated this way with the BRAS measurements.

## Ambisonics

Ambisonics describes the sound field around the listener with spherical
harmonics. Auralis uses the ACN channel order and SN3D normalisation (the
AmbiX convention).

- The engine supports orders 1 to 5. Order N has (N + 1)² channels: 4, 9, 16, 25
  or 36.
- The app lets you choose the order in the simulation settings. Order 2 (9 channels)
  is the default.
- The x axis points to the front, y to the left and z up.

The late reverberation of each channel is shaped noise. The noise of degrees 0 to 2
is drawn the same way at every order from 2 up, and each higher degree has its own
random stream. So the omni channel W does not change with the order, and neither do
the room parameters computed on it. A response of order N is exactly the first
(N + 1)² channels of a response of a higher order. The app never synthesises below
order 2, so its order 1 is the first 4 channels of order 2.

The big advantage of Ambisonics is head tracking. To follow a head turn, the
field is rotated with a matrix on its harmonics. No acoustic computation runs
again.

## The binaural decoder

The decoder turns Ambisonics into two ear signals. It places virtual
loudspeakers on a sphere and gives each one the HRTF of its direction.

Two decoder designs are available:

- **Dual-band** (the engine's default). Below 700 Hz, mode matching keeps the exact phase.
  Above, the max-rE weights give a better energy distribution. A diffuse-field
  equaliser keeps the timbre.
- **MagLS** (the app's default for listening). Above N c / (2πa), where N is the order and a the head
  radius, a low order cannot follow the phase between the ears. MagLS then
  fits only the magnitude of the HRTFs. Below the cutoff it is the same as
  the dual-band decoder.

Mean level error with FABIAN at order 2, over 300 directions:

| Decoder | 2 kHz | 4 kHz | 8 kHz |
|---|---|---|---|
| Dual-band | 3.5 dB | 4.1 dB | 4.8 dB |
| MagLS | 1.0 dB | 1.3 dB | 2.5 dB |

Use `ambidecode.decoder_filters(order, fs, hrtf_set=..., method="magls")` to
choose MagLS in Python. The app's listening uses MagLS, and
`/api/ambisonic/decoder?method=dual` gives the dual-band decoder.

## Higher orders

Higher orders give a sharper image and keep the level differences between the
ears up to higher frequencies. With the model head at 45°, order 5 follows
the head within 0.3 dB up to 1.6 kHz. Order 2 is within 0.55 dB there.

Level difference between the ears in the 0.8 to 1.6 kHz octave, model head at 45°:

| Order | Decoded | Error |
|---|---|---|
| 2 | 5.30 dB | 0.55 dB |
| 3 | 5.17 dB | 0.42 dB |
| 4 | 5.08 dB | 0.33 dB |
| 5 | 5.01 dB | 0.26 dB |

The head itself gives 4.75 dB. Above about 1.6 kHz every order drifts from the
head, because the head is then large against the wavelength.

Higher orders also cost more. Each pair stores (N + 1)² channels, so order 5 takes
4 times the disk space of order 2. The synthesis of a 3.3 s response took 0.84 s at
order 2 and 2.97 s at order 5 on a laptop. Head tracking in the browser runs one
convolver per channel, and the field turns in an AudioWorklet. In the browser, the
decoded output matches the engine's rotation and decoder within 3e-7 of its peak, at
orders 1 to 5.

## Equations and references

The head model, the late tail and the decoders are written out in part 5 of
{doc}`equations`. The cited works, MagLS among them, are listed in
{ref}`bib-binaural`.
