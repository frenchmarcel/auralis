# References

This page lists the methods, data and standards the engine uses, grouped by
topic. {doc}`../engine/equations` shows where each method enters the code.
A DOI is given when it could be checked.

(bib-textbooks)=
## Textbooks

- Kuttruff, H. (2016). *Room Acoustics*, 6th edition. CRC Press, Boca Raton.
- Vorländer, M. (2020). *Auralization. Fundamentals of Acoustics, Modelling,
  Simulation, Algorithms and Acoustic Virtual Reality*, 2nd edition.
  Springer, Cham.
- Allard, J. F., and Atalla, N. (2009). *Propagation of Sound in Porous Media.
  Modelling Sound Absorbing Materials*, 2nd edition. Wiley, Chichester.
- Cox, T. J., and D'Antonio, P. (2016). *Acoustic Absorbers and Diffusers.
  Theory, Design and Application*, 3rd edition. CRC Press, Boca Raton.
- Attenborough, K., Li, K. M., and Horoshenkov, K. (2007). *Predicting
  Outdoor Sound*. Taylor & Francis, London.
- Salomons, E. M. (2001). *Computational Atmospheric Acoustics*. Kluwer
  Academic Publishers, Dordrecht.
- Zotter, F., and Frank, M. (2019). *Ambisonics. A Practical 3D Audio Theory
  for Recording, Studio Production, Sound Reinforcement, and Virtual
  Reality*. Springer, Cham.
  [doi:10.1007/978-3-030-17207-7](https://doi.org/10.1007/978-3-030-17207-7)

(bib-fdtd)=
## Wave solver (FDTD)

- Botteldooren, D. (1995). Finite-difference time-domain simulation of
  low-frequency room acoustic problems. *Journal of the Acoustical Society of
  America* 98(6), 3302-3308.
  [doi:10.1121/1.413817](https://doi.org/10.1121/1.413817)
- Kowalczyk, K., and van Walstijn, M. (2008). Modelling frequency-dependent
  boundaries as digital impedance filters in FDTD and K-DWM room acoustics
  simulations. *Journal of the Audio Engineering Society* 56(7/8), 569-583.
- Kowalczyk, K., and van Walstijn, M. (2011). Room acoustics simulation using
  3-D compact explicit FDTD schemes. *IEEE Transactions on Audio, Speech, and
  Language Processing* 19(1), 34-46.
  [doi:10.1109/TASL.2010.2045179](https://doi.org/10.1109/TASL.2010.2045179)
- Bilbao, S. (2013). Modeling of complex geometries and boundary conditions
  in finite difference/finite volume time domain room acoustics simulation.
  *IEEE Transactions on Audio, Speech, and Language Processing* 21(7),
  1524-1533.
  [doi:10.1109/TASL.2013.2256897](https://doi.org/10.1109/TASL.2013.2256897)
- Bilbao, S., Hamilton, B., Botts, J., and Savioja, L. (2016). Finite volume
  time domain room acoustics simulation under general impedance boundary
  conditions. *IEEE/ACM Transactions on Audio, Speech, and Language
  Processing* 24(1), 161-173.
  [doi:10.1109/TASLP.2015.2500018](https://doi.org/10.1109/TASLP.2015.2500018)
- Hamilton, B., and Bilbao, S. (2017). FDTD methods for 3-D room acoustics
  simulation with high-order accuracy in space and time. *IEEE/ACM
  Transactions on Audio, Speech, and Language Processing* 25(11), 2112-2124.
  [doi:10.1109/TASLP.2017.2744799](https://doi.org/10.1109/TASLP.2017.2744799)
- Roden, J. A., and Gedney, S. D. (2000). Convolution PML (CPML). An
  efficient FDTD implementation of the CFS-PML for arbitrary media.
  *Microwave and Optical Technology Letters* 27(5), 334-339.
  [DOI link](https://doi.org/10.1002/1098-2760%2820001205%2927%3A5%3C334%3A%3AAID-MOP14%3E3.0.CO%3B2-A)
- Komatitsch, D., and Martin, R. (2007). An unsplit convolutional perfectly
  matched layer improved at grazing incidence for the seismic wave equation.
  *Geophysics* 72(5), SM155-SM167.
  [doi:10.1190/1.2757586](https://doi.org/10.1190/1.2757586)

(bib-numerics)=
## Numerical methods

- Sutherland, I. E., and Hodgman, G. W. (1974). Reentrant polygon clipping.
  *Communications of the ACM* 17(1), 32-42.
  [doi:10.1145/360767.360802](https://doi.org/10.1145/360767.360802)
  Used to clip wall triangles to the grid cells.
- Notay, Y. (2000). Flexible conjugate gradients. *SIAM Journal on Scientific
  Computing* 22(4), 1444-1460.
  [doi:10.1137/S1064827599362314](https://doi.org/10.1137/S1064827599362314)
- Notay, Y., and Vassilevski, P. S. (2008). Recursive Krylov-based multigrid
  cycles. *Numerical Linear Algebra with Applications* 15(5), 473-487.
  [doi:10.1002/nla.542](https://doi.org/10.1002/nla.542)
  The K-cycle of the sub-cell solver.
- Cuturi, M. (2013). Sinkhorn distances. Lightspeed computation of optimal
  transport. *Advances in Neural Information Processing Systems* 26,
  2292-2300. Used to share the conductance of an opening between cells.
- Arvo, J., and Kirk, D. (1990). Particle transport and image synthesis.
  *Computer Graphics (SIGGRAPH '90 Proceedings)* 24(4), 63-66.
  [doi:10.1145/97880.97886](https://doi.org/10.1145/97880.97886)
  Russian roulette for the rays.
- Weideman, J. A. C. (1994). Computation of the complex error function.
  *SIAM Journal on Numerical Analysis* 31(5), 1497-1518.
  [doi:10.1137/0731077](https://doi.org/10.1137/0731077)
  The Faddeeva function of the spherical-wave ground reflection.

(bib-ga)=
## Geometrical acoustics

- Allen, J. B., and Berkley, D. A. (1979). Image method for efficiently
  simulating small-room acoustics. *Journal of the Acoustical Society of
  America* 65(4), 943-950.
  [doi:10.1121/1.382599](https://doi.org/10.1121/1.382599)
- Borish, J. (1984). Extension of the image model to arbitrary polyhedra.
  *Journal of the Acoustical Society of America* 75(6), 1827-1836.
  [doi:10.1121/1.390983](https://doi.org/10.1121/1.390983)
- Krokstad, A., Strøm, S., and Sørsdal, S. (1968). Calculating the acoustical
  room response by the use of a ray tracing technique. *Journal of Sound and
  Vibration* 8(1), 118-125.
  [doi:10.1016/0022-460X(68)90198-3](https://doi.org/10.1016/0022-460X(68)90198-3)
- Vorländer, M. (1989). Simulation of the transient and steady-state sound
  propagation in rooms using a new combined ray-tracing/image-source
  algorithm. *Journal of the Acoustical Society of America* 86(1), 172-178.
  [doi:10.1121/1.398336](https://doi.org/10.1121/1.398336)
- Naylor, G. M. (1993). ODEON. Another hybrid room acoustical model.
  *Applied Acoustics* 38(2-4), 131-143.
  [doi:10.1016/0003-682X(93)90047-A](https://doi.org/10.1016/0003-682X(93)90047-A)
- Savioja, L., and Svensson, U. P. (2015). Overview of geometrical room
  acoustic modeling techniques. *Journal of the Acoustical Society of
  America* 138(2), 708-730.
  [doi:10.1121/1.4926438](https://doi.org/10.1121/1.4926438)
- Christensen, C. L., and Rindel, J. H. (2005). A new scattering method that
  combines roughness and diffraction effects. *Proceedings of Forum
  Acusticum 2005*, Budapest. The size-dependent scattering of the engine.
- Paris, E. T. (1928). On the coefficient of sound-absorption measured by the
  reverberation method. *Philosophical Magazine* (Series 7) 5(29), 489-497.
  [doi:10.1080/14786440308565092](https://doi.org/10.1080/14786440308565092)
  Random-incidence absorption of a locally reacting surface.
- Eyring, C. F. (1930). Reverberation time in "dead" rooms. *Journal of the
  Acoustical Society of America* 1(2A), 217-241.
  [doi:10.1121/1.1915175](https://doi.org/10.1121/1.1915175)
- Schroeder, M. R. (1996). The "Schroeder frequency" revisited. *Journal of
  the Acoustical Society of America* 99(5), 3240-3241.
  [doi:10.1121/1.414868](https://doi.org/10.1121/1.414868)
- Waterhouse, R. V. (1955). Interference patterns in reverberant sound
  fields. *Journal of the Acoustical Society of America* 27(2), 247-258.
  [doi:10.1121/1.1907509](https://doi.org/10.1121/1.1907509)

(bib-diffraction)=
## Edge diffraction

- Kouyoumjian, R. G., and Pathak, P. H. (1974). A uniform geometrical theory
  of diffraction for an edge in a perfectly conducting surface. *Proceedings
  of the IEEE* 62(11), 1448-1461.
  [doi:10.1109/PROC.1974.9651](https://doi.org/10.1109/PROC.1974.9651)
- Albani, M., Capolino, F., Maci, S., and Tiberio, R. (1997). Diffraction at
  a thick screen including corrugations on the top face. *IEEE Transactions
  on Antennas and Propagation* 45(2), 277-283.
  [doi:10.1109/8.560346](https://doi.org/10.1109/8.560346)
  Double diffraction over two edges.

(bib-air)=
## Air

- ISO 9613-1:1993. Acoustics. Attenuation of sound during propagation
  outdoors. Part 1: Calculation of the absorption of sound by the
  atmosphere. International Organization for Standardization, Geneva.
- Cramer, O. (1993). The variation of the specific heat ratio and the speed
  of sound in air with temperature, pressure, humidity, and CO2
  concentration. *Journal of the Acoustical Society of America* 93(5),
  2510-2516. [doi:10.1121/1.405827](https://doi.org/10.1121/1.405827)
- Davis, R. S. (1992). Equation for the determination of the density of
  moist air (1981/91). *Metrologia* 29(1), 67-70.
  [doi:10.1088/0026-1394/29/1/008](https://doi.org/10.1088/0026-1394/29/1/008)
  Saturation vapour pressure and enhancement factor.

(bib-materials)=
## Materials

- Delany, M. E., and Bazley, E. N. (1970). Acoustical properties of fibrous
  absorbent materials. *Applied Acoustics* 3(2), 105-116.
  [doi:10.1016/0003-682X(70)90031-9](https://doi.org/10.1016/0003-682X(70)90031-9)
- Miki, Y. (1990). Acoustical properties of porous materials. Modifications
  of Delany-Bazley models. *Journal of the Acoustical Society of Japan (E)*
  11(1), 19-24. [doi:10.1250/ast.11.19](https://doi.org/10.1250/ast.11.19)
- Johnson, D. L., Koplik, J., and Dashen, R. (1987). Theory of dynamic
  permeability and tortuosity in fluid-saturated porous media. *Journal of
  Fluid Mechanics* 176, 379-402.
  [doi:10.1017/S0022112087000727](https://doi.org/10.1017/S0022112087000727)
- Champoux, Y., and Allard, J. F. (1991). Dynamic tortuosity and bulk modulus
  in air-saturated porous media. *Journal of Applied Physics* 70(4),
  1975-1979. [doi:10.1063/1.349482](https://doi.org/10.1063/1.349482)
- Maa, D.-Y. (1998). Potential of microperforated panel absorber. *Journal of
  the Acoustical Society of America* 104(5), 2861-2866.
  [doi:10.1121/1.423870](https://doi.org/10.1121/1.423870)
- Kristiansen, U. R., and Vigran, T. E. (1994). On the design of resonant
  absorbers using a slotted plate. *Applied Acoustics* 43(1), 39-48.
  [doi:10.1016/0003-682X(94)90039-6](https://doi.org/10.1016/0003-682X(94)90039-6)
- ISO 354:2003. Acoustics. Measurement of sound absorption in a
  reverberation room. International Organization for Standardization,
  Geneva.
- ISO 17497-1:2004. Acoustics. Sound-scattering properties of surfaces.
  Part 1: Measurement of the random-incidence scattering coefficient in a
  reverberation room. International Organization for Standardization,
  Geneva.
- ISO 17497-2:2012. Acoustics. Sound-scattering properties of surfaces.
  Part 2: Measurement of the directional diffusion coefficient in a free
  field. International Organization for Standardization, Geneva.

(bib-outdoor)=
## Outdoor propagation

- Plovsing, B. (2006). Nord2000. Comprehensive outdoor sound propagation
  model. Part 1: Propagation in an atmosphere without significant
  refraction. DELTA report AV 1849/00, revised 2006. DELTA, Hørsholm.
- Plovsing, B. (2006). Nord2000. Comprehensive outdoor sound propagation
  model. Part 2: Propagation in an atmosphere with refraction. DELTA report
  AV 1851/00, revised 2006. DELTA, Hørsholm.
- Jonasson, H., and Storeheier, S. (2001). Nord 2000. New Nordic prediction
  method for rail traffic noise. SP Rapport 2001:11. SP Swedish National
  Testing and Research Institute, Borås. The ground classes A to G.
- Attenborough, K. (1985). Acoustical impedance models for outdoor ground
  surfaces. *Journal of Sound and Vibration* 99(4), 521-544.
  [doi:10.1016/0022-460X(85)90538-3](https://doi.org/10.1016/0022-460X(85)90538-3)
- Attenborough, K., Bashir, I., and Taherzadeh, S. (2011). Outdoor ground
  impedance models. *Journal of the Acoustical Society of America* 129(5),
  2806-2819. [doi:10.1121/1.3569740](https://doi.org/10.1121/1.3569740)
- Attenborough, K., Taherzadeh, S., Bass, H. E., et al. (1995). Benchmark cases for outdoor sound propagation
  models. *Journal of the Acoustical Society of America* 97(1), 173-191.
  [doi:10.1121/1.412302](https://doi.org/10.1121/1.412302)
- Embleton, T. F. W., Piercy, J. E., and Daigle, G. A. (1983). Effective flow
  resistivity of ground surfaces determined by acoustical measurements.
  *Journal of the Acoustical Society of America* 74(4), 1239-1244.
  [doi:10.1121/1.390029](https://doi.org/10.1121/1.390029)
- Daigle, G. A., Piercy, J. E., and Embleton, T. F. W. (1983). Line-of-sight
  propagation through atmospheric turbulence near the ground. *Journal of
  the Acoustical Society of America* 74(5), 1505-1513.
  [doi:10.1121/1.390152](https://doi.org/10.1121/1.390152)
- Clifford, S. F., and Lataitis, R. J. (1983). Turbulence effects on acoustic
  wave propagation over a smooth surface. *Journal of the Acoustical Society
  of America* 73(5), 1545-1550.
  [doi:10.1121/1.389416](https://doi.org/10.1121/1.389416)
- Gilbert, K. E., and Di, X. (1993). A fast Green's function method for
  one-way sound propagation in the atmosphere. *Journal of the Acoustical
  Society of America* 94(4), 2343-2352.
  [doi:10.1121/1.407454](https://doi.org/10.1121/1.407454)

(bib-binaural)=
## Binaural rendering and Ambisonics

- Woodworth, R. S. (1938). *Experimental Psychology*. Holt, New York. The
  interaural time difference of a spherical head.
- Kuhn, G. F. (1977). Model for the interaural time differences in the
  azimuthal plane. *Journal of the Acoustical Society of America* 62(1),
  157-167. [doi:10.1121/1.381498](https://doi.org/10.1121/1.381498)
- Brown, C. P., and Duda, R. O. (1998). A structural model for binaural sound
  synthesis. *IEEE Transactions on Speech and Audio Processing* 6(5),
  476-488. [doi:10.1109/89.709673](https://doi.org/10.1109/89.709673)
- Cook, R. K., Waterhouse, R. V., Berendt, R. D., Edelman, S., and Thompson,
  M. C. (1955). Measurement of correlation coefficients in reverberant sound
  fields. *Journal of the Acoustical Society of America* 27(6), 1072-1077.
  [doi:10.1121/1.1908122](https://doi.org/10.1121/1.1908122)
  The coherence of two points in a diffuse field.
- Brinkmann, F., Lindau, A., Weinzierl, S., van de Par, S., Müller-Trapet,
  M., Opdam, R., and Vorländer, M. (2017). A high resolution and
  full-spherical head-related transfer function database for different
  head-above-torso orientations. *Journal of the Audio Engineering Society*
  65(10), 841-848.
  [doi:10.17743/jaes.2017.0033](https://doi.org/10.17743/jaes.2017.0033)
  The FABIAN head.
- The FABIAN head-related transfer function data base, head-and-torso
  measurements with the neutral head orientation. TU Berlin, DepositOnce.
  [doi:10.14279/depositonce-5718.4](https://doi.org/10.14279/depositonce-5718.4)
  Licence CC BY 4.0.
- Nachbar, C., Zotter, F., Deleflie, E., and Sontacchi, A. (2011). AmbiX. A
  suggested Ambisonics format. *Ambisonics Symposium 2011*, Lexington.
- Schörkhuber, C., Zaunschirm, M., and Höldrich, R. (2018). Binaural
  rendering of Ambisonic signals via magnitude least squares. *Fortschritte
  der Akustik, DAGA 2018*, Munich. The MagLS decoder.
- Zaunschirm, M., Schörkhuber, C., and Höldrich, R. (2018). Binaural
  rendering of Ambisonic signals by head-related impulse response time
  alignment and a diffuseness constraint. *Journal of the Acoustical Society
  of America* 143(6), 3616-3627.
  [doi:10.1121/1.5040489](https://doi.org/10.1121/1.5040489)
- Zotter and Frank (2019), listed under {ref}`bib-textbooks`, for the max-rE
  weights and the mode-matching decoder.

(bib-parameters)=
## Room acoustic parameters and speech

- Schroeder, M. R. (1965). New method of measuring reverberation time.
  *Journal of the Acoustical Society of America* 37(3), 409-412.
  [doi:10.1121/1.1909343](https://doi.org/10.1121/1.1909343)
- Steeneken, H. J. M., and Houtgast, T. (1980). A physical method for
  measuring speech-transmission quality. *Journal of the Acoustical Society
  of America* 67(1), 318-326.
  [doi:10.1121/1.384464](https://doi.org/10.1121/1.384464)
- Schroeder, M. R. (1981). Modulation transfer functions. Definition and
  measurement. *Acustica* 49, 179-182. The MTF from an impulse response.

(bib-standards)=
## Standards

- ISO 3382-1:2009. Acoustics. Measurement of room acoustic parameters.
  Part 1: Performance spaces. International Organization for
  Standardization, Geneva.
- ISO 3382-2:2008. Acoustics. Measurement of room acoustic parameters.
  Part 2: Reverberation time in ordinary rooms. International Organization
  for Standardization, Geneva.
- ISO 3382-3:2022. Acoustics. Measurement of room acoustic parameters.
  Part 3: Open plan offices. International Organization for
  Standardization, Geneva.
- ISO 9613-1:1993, ISO 354:2003, ISO 17497-1:2004 and ISO 17497-2:2012 are
  listed under {ref}`bib-air` and {ref}`bib-materials`.
- IEC 60268-16:2020. Sound system equipment. Part 16: Objective rating of
  speech intelligibility by speech transmission index, edition 5.
  International Electrotechnical Commission, Geneva.
- IEC 61672-1:2013. Electroacoustics. Sound level meters. Part 1:
  Specifications. International Electrotechnical Commission, Geneva. The A
  and C weightings.
- IEC 61260-1:2014. Electroacoustics. Octave-band and fractional-octave-band
  filters. Part 1: Specifications. International Electrotechnical
  Commission, Geneva. The engine does not use these filters. See
  {doc}`../engine/equations`.
- ANSI/ASA S12.2. Criteria for evaluating room noise. Acoustical Society of
  America, Melville. The NC curves.

(bib-bras)=
## Validation data (BRAS)

- Aspöck, L., Brinkmann, F., Ackermann, D., Weinzierl, S., and Vorländer, M.
  (2020). BRAS. Benchmark for Room Acoustical Simulation, version 3. TU
  Berlin, DepositOnce.
  [doi:10.14279/depositonce-6726.3](https://doi.org/10.14279/depositonce-6726.3)
  Licence CC BY-SA 4.0.
- Brinkmann, F., Aspöck, L., Ackermann, D., Opdam, R., Vorländer, M., and
  Weinzierl, S. (2021). A benchmark for room acoustical simulation. Concept
  and database. *Applied Acoustics* 176, 107867.
  [doi:10.1016/j.apacoust.2020.107867](https://doi.org/10.1016/j.apacoust.2020.107867)
- Brinkmann, F., Aspöck, L., Ackermann, D., Lepa, S., Vorländer, M., and
  Weinzierl, S. (2019). A round robin on room acoustical simulation and
  auralization. *Journal of the Acoustical Society of America* 145(4),
  2746-2760. [doi:10.1121/1.5096178](https://doi.org/10.1121/1.5096178)
