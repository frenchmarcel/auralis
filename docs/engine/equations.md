# Equations and schemes

This page gives the equations of each part of the engine, in the form the code
implements them. Each item names the module and the function where the code
lives, so you can check one against the other. Where the code differs from
the textbook form, the text says how.

The methods are cited by author and year. The full references are in
{doc}`../reference/bibliography`.

**Notation.** $c$ is the speed of sound, $h$ the cell size of the wave grid,
$\Delta t$ its time step and $\lambda = c\,\Delta t / h$ the Courant number.
$p_i^n$ is the pressure in cell $i$ at step $n$. $f$ is the frequency,
$\omega = 2\pi f$ and $k = \omega / c$. The engine uses the time convention
$e^{+j\omega t}$. Admittances are normalised: $\gamma = \rho_0 c_0 / Z$.

## 1. Wave solver

### Grid and time step

The cell size follows from the transition frequency $f_c$. The grid must
carry waves up to $1.5 f_c$ with $N_{ppw}$ points per wavelength
(`BakeConfig.fdtd_ppw`, 9 by default):

$$
h = \frac{c}{N_{ppw} \cdot 1.5 f_c} = \frac{c}{13.5 f_c}, \qquad
\Delta t = \frac{\lambda h}{c}.
$$

The Courant number is $\lambda = 1/\sqrt{3}$ for a second-order run and
$\lambda = 0.499$ for a fourth-order run (the default). In a fourth-order run,
the second-order cells use the same $\lambda$.

Code: `fdtd.wave_dx`, `fdtd.FdtdGrid.__init__`, the constants `_LAMBDA` and
`_LAMBDA4` in `fdtd.py`.

### Interior update

The solver integrates the pressure-only wave equation
$\partial_t^2 p = c^2 \nabla^2 p$ with a leapfrog step in time. In the
interior, a second-order cell uses the 7-point stencil:

$$
p_i^{n+1} = (2 - 6\lambda^2)\, p_i^n + \lambda^2 \sum_{j \in \mathcal{N}_1(i)} p_j^n - p_i^{n-1}.
$$

A fourth-order cell adds the second neighbours along each axis. Per axis, the
second derivative uses the weights $(-\tfrac{1}{12}, \tfrac{4}{3}, -\tfrac{5}{2}, \tfrac{4}{3}, -\tfrac{1}{12})$:

$$
p_i^{n+1} = \left(2 - \tfrac{15}{2}\lambda^2\right) p_i^n
+ \tfrac{4}{3}\lambda^2 \sum_{j \in \mathcal{N}_1(i)} p_j^n
- \tfrac{1}{12}\lambda^2 \sum_{j \in \mathcal{N}_2(i)} p_j^n
- p_i^{n-1}.
$$

$\mathcal{N}_1(i)$ holds the 6 face neighbours and $\mathcal{N}_2(i)$ the 6
cells two steps away along the axes. The time step stays second order.

Without the wall closure (below), a cell runs at fourth order only if all 12
cells are air, its volume factor is 1, it has no link, no volume damping, and
it is outside the absorbing layer and its collar. The cells within two cells
of a wall then run at second order. This is the case in closed rooms with the
default conformal correction. In all other fourth-order runs, the wall
closure is on and the fourth-order stencil reaches the walls.

Code: `fdtd.run_grid_python` (the reference loop, double precision), the
native loop in `native/src/aur_native.cpp` and the CUDA kernel
`aur_fdtd_step4` in `native/src/aur_cuda.cu` (single precision). The
coefficients are `c4_c`, `c4_nb` and `c4_nb2` of `FdtdGrid`.

### Stability and dispersion

Insert a plane wave $p_i^n = e^{j(\omega n \Delta t - \mathbf{k}\cdot\mathbf{x}_i)}$
and write $s_a = \sin^2(k_a h / 2)$ for each axis $a$. The second-order scheme
gives

$$
\sin^2\!\left(\frac{\omega \Delta t}{2}\right) = \lambda^2 \sum_{a=1}^{3} s_a .
$$

The fourth-order stencil has the symbol $-4\left(s_a + s_a^2/3\right)$ per
axis, so

$$
\sin^2\!\left(\frac{\omega \Delta t}{2}\right) = \lambda^2 \sum_{a=1}^{3} \left(s_a + \frac{s_a^2}{3}\right).
$$

The scheme is stable when the right-hand side stays below 1 for every $\mathbf{k}$.
Its largest value is $3\lambda^2$ at second order and $4\lambda^2$ at fourth
order. This gives the limits $\lambda \le 1/\sqrt{3}$ and $\lambda \le 1/2$.
The code sits on the limit at second order and 0.2 % below it at fourth
order.

The numerical phase speed is $\omega / (c\,|\mathbf{k}|)$ from these relations.
It is below 1 and depends on the direction. This is why the grid band ends at
$1.5 f_c$ and the crossover keeps only the part below $f_c$.

### The general cell update

Cells next to walls, cells with a volume correction, links or damping use one
general update. In the code it reads

$$
\phi_i \left(p_i^{n+1} - 2p_i^n + p_i^{n-1}\right)
= \lambda^2 \sum_{j \in \mathcal{A}(i)} \left(p_j^n - p_i^n\right)
- (\Gamma_i + s_i)\left(p_i^{n+1} - p_i^{n-1}\right)
- \lambda \Delta t\, D_i^n .
$$

- $\mathcal{A}(i)$ holds the face neighbours that are air. A solid face adds
  nothing to the sum, so with no other term it is rigid.
- $\phi_i \ge 1$ is the relative volume of the cell (conformal correction,
  below). It is 1 elsewhere.
- $\Gamma_i = \frac{\lambda}{2} \sum_{f} w_f\, g_{\infty,f}$ sums over the wall
  faces of the cell. $w_f$ is the area weight of the face and $g_{\infty,f}$ the
  instantaneous part of its admittance.
- $s_i = \sigma_i \Delta t / 2$ is a volume damping (a sponge layer, or the
  cells of the absorbing layer that touch a solid).
- $D_i^n$ is the drive of the dynamic wall filters (below).

The code solves it for $p_i^{n+1}$. With $K_i$ the number of air neighbours
and $\delta_i = \phi_i + \Gamma_i + s_i$:

$$
p_i^{n+1} = \frac{(2\phi_i - K_i \lambda^2)\, p_i^n + \lambda^2 \sum_{j \in \mathcal{A}(i)} p_j^n
+ (\Gamma_i + s_i - \phi_i)\, p_i^{n-1} - \lambda \Delta t\, D_i^n}{\delta_i}.
$$

The four factors are stored per cell as `c_now`, `c_nb`, `c_old` and
`c_drv`. Links (conformal apertures and sub-cell openings) then add
$\lambda^2 w_l (p_j^n - p_i^n) / \delta_i$ for each link $l$ of the cell. The
absorbing layer adds its own terms (below).

Divided by $\Delta t^2$, the update is a finite-volume form of

$$
\phi\, \partial_t^2 p = c^2 \nabla^2 p - \frac{c}{h} \sum_f w_f\, \left(y_f * \partial_t p\right) - \sigma\, \partial_t p ,
$$

where $y_f$ is the impulse response of the face admittance. For a plane wall
this is the locally reacting condition
$\partial_n p = -\frac{1}{c}\, \gamma * \partial_t p$.

Code: `FdtdGrid.__init__`, `run_grid_python`, and the kernels
`aur_fdtd_step2`, `aur_fdtd_step4`, `aur_fdtd_links` and `aur_fdtd_drive_csr`.

### Locally reacting walls

Each material becomes an admittance filter of the form

$$
\gamma(s) = g_\infty + \sum_{k=1}^{2} \frac{A_k}{s + l_k}
+ \sum_{r} \frac{a_r\, s}{s^2 + \beta_r s + \omega_r^2}, \qquad s = j\omega .
$$

The first sum holds two relaxation branches. The second holds resonant
sections (mass, spring and damping). Each wall face takes the filter of the
material of the solid cell behind it, times its area weight $w_f$:

- Without the conformal correction, $w_f = \max(|n_a|, 0.05)$, where $n_a$ is
  the component along the face axis of the normal of the nearest triangle.
  The staircase exposes $|n_x| + |n_y| + |n_z|$ times the true area, and
  $\sum_a n_a^2 = 1$ restores it.
- With the conformal correction, $w_f$ is the true area of the triangles that
  project on that face, divided by $h^2$, clipped to $[0.05, 3]$.

**Branches.** A branch has a state $\psi_k$ with $\dot\psi_k = -l_k \psi_k + A_k p$.
The code integrates it exactly over one step, with the input taken as the
trapezoidal mean:

$$
\psi_k^{n+1} = e^{-l_k \Delta t}\, \psi_k^n
+ \frac{A_k}{l_k}\left(1 - e^{-l_k \Delta t}\right) \frac{p^{n+1} + p^n}{2}.
$$

Its drive is $\dot\psi_k = A_k p^n - l_k \psi_k^n$. In the Laplace domain this
is $s\, A_k / (s + l_k)\, p$, the branch admittance times $s$. The constant
part $g_\infty$ is the implicit term $\Gamma_i$ above.

**Resonant sections.** A section has two states $x = (x_1, x_2)$ with
$\dot x = M x + B p$, $M = \begin{pmatrix} 0 & 1 \\ -\omega_r^2 & -\beta_r \end{pmatrix}$
and $B = (0, 1)^T$. The code uses the exact propagator:

$$
x^{n+1} = E\, x^n + G\, \frac{p^{n+1} + p^n}{2}, \qquad
E = e^{M \Delta t}, \qquad G = M^{-1}(E - I) B .
$$

Its drive is $r_A p^n - r_1 x_1^n - r_2 x_2^n$. For a physical section,
$(r_A, r_1, r_2) = (a_r, a_r\omega_r^2, a_r\beta_r)$, and the drive equals
$a_r \dot x_2$, that is $s \cdot a_r s / (s^2 + \beta_r s + \omega_r^2)\, p$.
The fit of a panel may tune $r_A$, $r_1$ and $r_2$ freely to place the zeros
on the grid (`reflection.polish_resonant`).

The total drive of a cell is $D_i = \sum_f w_f\, d_f$ over its dynamic faces.

Code: `FdtdGrid.__init__` (tables `f_e`, `f_g`, `r_E`, `r_G`), `fdtd._soss_prop`,
`run_grid_python`, and the kernels `aur_fdtd_phi` and `aur_fdtd_psir`.

### The discrete reflection of a wall

The wall filters are fitted on the reflection the grid itself gives, not on
the continuous admittance. For a plane wave at normal incidence on a
second-order wall cell, with $z = e^{j\omega\Delta t}$ and $\sin(\kappa h/2) = \sin(\omega \Delta t/2)/\lambda$:

$$
B(z) = \sum_k A_k - \sum_k \frac{A_k (1 - e^{-l_k\Delta t})\,(z + 1)}{2\,(z - e^{-l_k\Delta t})}
+ B_{res}(z),
$$

$$
W = (1 + \Gamma)\, z - (2 - \lambda^2) - (\Gamma - 1)\, z^{-1} + \lambda \Delta t\, B(z),
\qquad \Gamma = \frac{\lambda g_\infty}{2},
$$

$$
R = \frac{\lambda^2 e^{j\kappa h} - W}{W - \lambda^2 e^{-j\kappa h}} .
$$

$B_{res}$ is the drive of the resonant sections in the $z$ domain. A second
function models the fourth-order wall closure, with the evanescent mode of
the fourth-order stencil.

Code: `reflection.wall_R_discrete`, `reflection._wall_R_discrete4`,
`reflection._res_B_z`.

### Fitting a wall

**Physical materials** (porous layers, screens, perforated sheets, measured
complex tables, inferred models) go through one fit. The target is
$R_m = (1 - \gamma)/(1 + \gamma)$ of the model at normal incidence. The error
of a candidate is

$$
\varepsilon = \operatorname{mean}_f \left| R(f)\, e^{-j\theta_0(f)} - R_m(f) \right|,
$$

over 40 frequencies from 30 Hz to $f_{max}/1.5$. $\theta_0$ is the phase of the
rigid discrete wall: it removes the half-cell reference plane of the grid.

1. A complex fit of $g_\infty$ and two branches on the discrete $R$, with a
   weight $\min(\max(\sqrt{f_{top}/f}, 1), 4)$ that favours low frequencies and
   a penalty $10 \max(|R| - 1, 0)^2$ up to $0.45/\Delta t$. Poles are capped at
   $l \le 0.6/\Delta t$.
2. If the result is active ($|R|$ above 1 by more than $10^{-4}$), the same fit
   with a penalty weight of $10^5$.
3. If the best error is above 0.05, a passive fit with 1 to 3 resonant
   sections. It is kept if it is passive and 20 % better.

A panel spec uses its own path: resonant sections from the panel model,
pre-compensated for the grid, then branches fitted around them.

**Materials given by α only** use a fit on random-incidence absorption. The
fitted form is $\gamma = g + \frac{a_1}{s + l_1} + \frac{b_2 s}{s + n_2}$, which maps
to $g_\infty = g + b_2$, $A = (a_1, -b_2 n_2)$, $l = (l_1, n_2)$. The cost is
$\operatorname{mean}\left(\alpha_{rand}(\gamma(f)) - \alpha(f)\right)^2$ on 48
frequencies, with the Paris integral for a locally reacting surface:

$$
\alpha_{rand}(\gamma) = 8\, \operatorname{Re}(\gamma) \int_0^1 \frac{\mu^2}{|\mu + \gamma|^2}\, d\mu ,
$$

computed with 48-point Gauss-Legendre quadrature.

Code: `fdtd.fit_physical_wall`, `reflection.fit_admittance_complex`,
`reflection.fit_wall_table`, `reflection.fit_admittance_random`,
`reflection.alpha_random`.

### Passivity

A filter that is passive in continuous time can create energy on the grid.
The code computes the admittance the grid realises:

$$
Y_d(\omega) = g_\infty + \frac{\Delta t}{j \sin(\omega \Delta t)}
\sum_k A_k \left[1 - \frac{(1 - e^{-l_k\Delta t})(z + 1)}{2\,(z - e^{-l_k\Delta t})}\right],
$$

on 8192 frequencies in $(0, \pi/\Delta t)$. It follows from the ratio of the
drive term $\lambda \Delta t\, B$ to the implicit term
$\lambda g (z - z^{-1})/2 = j \lambda g \sin(\omega\Delta t)$. If
$\min \operatorname{Re} Y_d < 0$, the code refits with the poles capped at
$0.6/\Delta t$. If that is not enough, it raises $g_\infty$ by 1.05 times the
deficit. Either repair prints a warning with the change of α at 125 Hz.

In a closed room, a wall with a physical model gets one more resonant section
with $\omega_r = 2\pi \cdot 0.2$ Hz, $\beta_r = 2\pi \cdot 4$ Hz and
$a_r = 0.01\,\beta_r$. It is a conductance of 0.01 near 1 Hz and about
$10^{-5}$ at 125 Hz. It damps the slow drift of the room's pressure mode.

Code: `fdtd.wall_passivity`, `fdtd._run_low_band`.

### Conformal correction, default form

A plain voxel grid puts walls on a staircase. The conformal correction gives
the cut cells their true air volume.

1. The air fraction of each coarse solid cell comes from a subgrid with cells
   of $h/F$ ($F = 3$, or 2 when memory is short), flooded from the coarse air.
   The subgrid classes a thin layer of air as solid along each wall. The code
   adds it back as $A_{cell}\, r_F / h^3$ with $r_F = \frac{\sqrt{3}}{2}\, h/F$.
2. Each solid cell with air neighbours gives its air fraction in equal shares
   to its air face neighbours. A solid cell with no air neighbour relays its
   fraction through its neighbours that have one.
3. $\phi_i = 1 + \sum$ (received fractions), capped at 4.
4. The default form then spreads the excess over 2 to 3 layers with 8 sweeps
   of a conservative diffusion,
   $e_i \leftarrow e_i + 0.15 \sum_{j \in \mathcal{A}(i)} (e_j - e_i)$.
   The total volume does not change.

The cell then has the true volume $\phi_i h^3$ in the general update, and its
wall faces carry their true areas. Its conductances along the wall stay those
of a full face. The added volume therefore acts as a compliance without the
matching mass.

Code: `conformal.conformal_corrections`, `conformal.fine_air_fractions`,
`conformal.wall_face_areas`, `fdtd.cached_conformal`.

### Conformal correction, anisotropic form

The anisotropic form skips the diffusion and keeps the excess split by the
axis along which it was given: $e_{i,a}$ for $a = x, y, z$. A face of axis $b$
between air cells $i$ and $j$ gets an extra aperture

$$
w_{ij} = \tfrac{1}{2}\left(E_{i,b} + E_{j,b}\right), \qquad E_{i,b} = \sum_{a \ne b} e_{i,a} .
$$

It enters as a symmetric link $\lambda^2 w_{ij}(p_j^n - p_i^n)/\delta_i$. The
conductance of that face becomes $1 + w_{ij}$. The slab given by a wall
normal to $a$ then conducts flow parallel to the wall, so the cut layer has
both its volume and its mass.

Code: `conformal.conformal_corrections(per_axis=True)`, `FdtdGrid.__init__`
(`excess_axis`), `gridnative.links`.

### Fourth order up to the walls

With the wall closure, each solid face and grid border acts as a mirror for
the fourth-order stencil. A missing neighbour at $+1$ is replaced by the cell
itself, one at $+2$ by the cell at $-1$. This is the even extension of the
field, so a rigid face is an exact image plane. Each axis operator is then
symmetric and keeps the free-space spectrum, with the same time step.

`BakeConfig.fdtd_wall_order4` is `None` by default. This turns the closure on
at fourth order, except with the default isotropic conformal correction of
closed rooms. There, the closure and the slow wall layer of that correction
together lengthen the decay. `True` or `False` force it. The wall filters are
then fitted against the discrete reflection of the closure
(`reflection._wall_R_discrete4`).

Wall faces and their filters keep their flux on the first cell, as at second
order. A cell with its own coefficients (wall faces, volume factor, aperture
links, wall filters) then uses

$$
p_i^{n+1} = \frac{\left(2\phi_i - \tfrac{15}{2}\lambda^2\right) p_i^n
+ \lambda^2 \left(\tfrac{4}{3} \sum_{\mathcal{N}_1} p_j^n - \tfrac{1}{12} \sum_{\mathcal{N}_2} p_j^n\right)
+ (\Gamma_i + s_i - \phi_i)\, p_i^{n-1} - \lambda\Delta t\, D_i^n}{\delta_i}.
$$

The sums run over the mirror cells. The absorbing layer, its collar, sponge
cells and the cells of sub-cell openings stay at second order: the
fourth-order time step leaves no margin for a link of several faces.

Code: `FdtdGrid._wall_closure`, `fdtd.resolve_wall_order4`.

### Absorbing layer (CPML)

Open scenes end in a convolutional perfectly matched layer of $N = 14$ cells.
Let $u \in [0, 1]$ be the depth in the layer, over its $N - 1$ active cells. The
profiles are

$$
\sigma \Delta t = \sigma_{max}\Delta t\, u^m, \qquad
\sigma_{max} \Delta t = \frac{(m + 1) \ln(1/R_0)\, \lambda}{2N}, \qquad
\alpha \Delta t = 0.06\,(1 - u),
$$

with $m = 3$, $R_0 = 10^{-6}$ and $\kappa = 1$. The recursive convolution
coefficients are

$$
b = e^{-(\sigma + \alpha)\Delta t}, \qquad a = \frac{\sigma}{\sigma + \alpha}\,(b - 1).
$$

Along each axis of the layer, the code keeps a state $\psi$ at the half nodes
and a state $\Phi$ at the cells:

$$
\begin{aligned}
\psi_{i+1/2} &\leftarrow b\, \psi_{i+1/2} + a\, (p_{i+1}^n - p_i^n), \\
\Delta\psi_i &= \psi_{i+1/2} - \psi_{i-1/2}, \\
\Phi_i &\leftarrow b\, \Phi_i + a \left(p_{i+1}^n - 2p_i^n + p_{i-1}^n + \Delta\psi_i\right), \\
p_i^{n+1} &\mathrel{+}= \lambda^2 \left(\Delta\psi_i + \Phi_i\right).
\end{aligned}
$$

This is the recursive convolution of Roden and Gedney (2000), written for the
pressure-only wave equation with compact differences. The layer runs at
second order. Cells with a solid neighbour are left out of the tables (they
can start an edge instability). Those inside the layer get the layer's
profile as a volume damping $s = \sum_a \sigma_a \Delta t / 2$ instead. The
outer faces of the grid are matched walls ($\gamma = 1$).

An open scene runs a second time in an empty box with the same grid. The
difference $p - p_0$ is the field scattered by the scene, free of the small
echo of the layer. The direct sound is added back in closed form (see
calibration).

Code: `FdtdGrid.__init__` (CPML tables), `fdtd._cpml_channel_damping`,
`run_grid_python`, the kernels `aur_fdtd_cpml_psi` and `aur_fdtd_cpml_apply`,
`dense.run_empty` for the empty box.

### Source and receivers

The source signal is a differentiated Gaussian with its spectral peak at
$f_p = f_{max}/3.2 = 1.5 f_c / 3.2$:

$$
s(t) = -\frac{t - t_0}{\sigma_s} \exp\!\left(-\frac{(t - t_0)^2}{2\sigma_s^2}\right),
\qquad \sigma_s = \frac{1}{2\pi f_p}, \qquad t_0 = 5\sigma_s ,
$$

normalised to a peak of 1. It has no DC content.

It is a soft source. After each step, the code adds $s^n w_i / \phi_i$ to the 8
cells around the source. The $w_i$ are trilinear weights that sum to 1. The
division by $\phi_i$ keeps the injected volume the same in a cut cell, whose
volume is $\phi_i h^3$. Receivers read $\sum_i w_i p_i$ with the same trilinear
weights.

**Directive source.** A grid dipole is a pair of unit sources $+1$ and $-1$
at $\mathbf{x} \pm \frac{h_d}{2}\mathbf{u}$, with $h_d = 2h$. The code runs
the monopole and the dipole and combines them per frequency:

$$
P = a(f)\, P_{mono} + \left(1 - a(f)\right) \frac{P_{dip}}{D(f)},
\qquad D(f) = 2j \sin\!\left(\frac{\pi f h_d}{c}\right).
$$

$D$ is the on-axis gain of the grid dipole. Its inverse is regularised as
$D^* / (|D|^2 + \epsilon^2)$ with $\epsilon = 2\sin(\pi \cdot 20\,\text{Hz}\cdot h_d / c)$.
The pattern $a + (1 - a)\cos\theta$ has the power $a^2 + (1 - a)^2/3$ relative to
an omni source with the same on-axis level. The code sets it equal to the
spherical mean $p$ of the directivity table, clipped to $[0.25, 1]$:

$$
a = \frac{1 + \sqrt{12 p - 3}}{4}.
$$

$a(f)$ is interpolated in $\log f$ between the octaves, with $a = 1$ at 31.25 Hz.

Code: `fdtd.source_pulse`, `FdtdGrid.taps`, `FdtdGrid.source_taps`,
`fdtd._dipole_taps`, `fdtd._first_order_filters`,
`directivity.Directivity.first_order_weights`.

### Calibration and output

A run on an empty cube gives the pressure $p_{ff}$ at $d_{ref} = 12h$ from the
source. Its spectrum $S(f)$ defines a Wiener filter

$$
C(f) = \frac{T(f)\, S^*(f)}{|S(f)|^2 + \rho \max|S|^2}, \qquad
T(f) = \frac{e^{-j 2\pi f d_{ref}/c}}{d_{ref}}, \qquad \rho = 10^{-3}.
$$

A run then gives the response $H = C \cdot \operatorname{FFT}(p)$. This is the
convention of the geometrical solver: a direct sound of amplitude $1/d$ after
$d/c$.

- **Closed room.** $H = C \cdot \operatorname{FFT}(p) \cdot H_{ss}(f)$, with a
  fourth-order Butterworth high-pass at $f_{ss} = 16$ Hz:
  $H_{ss} = \frac{q^4}{(q^2 + 2\sin(\pi/8)\, q + 1)(q^2 + 2\sin(3\pi/8)\, q + 1)}$,
  $q = j f / f_{ss}$. A room pressurised below its first mode has no real
  counterpart, and a loudspeaker does not radiate there.
- **Open scene.** $H = C \cdot \operatorname{FFT}(p - p_0) + \beta(f)\,
  \frac{e^{-j\omega d/c}}{d}$, where $\beta = |S|^2 / (|S|^2 + \rho\max|S|^2)$
  is the band of the Wiener filter.

The response is resampled from the grid rate to the output rate by zero
padding in the frequency domain, and scaled by $f_{grid} / f_s$ so that its
spectrum keeps the $1/d$ level.

Code: `fdtd.free_field_calibration`, `fdtd.subsonic_highpass`,
`fdtd._resample_fft`, `fdtd._run_low_band`.

### Air absorption in the wave band

The wave solver has no air absorption. Below 1 kHz it is small. At 20 °C and
50 % humidity, ISO 9613-1 gives 0.0013 dB/m at 250 Hz and 0.0027 dB/m at
500 Hz. Over one second of travel this is 0.45 and 0.94 dB, against a decay of
30 to 60 dB per second in a room with a reverberation time of 1 to 2 s. The
speed of sound of the grid is the same as for the rays (Cramer, below).

### Openings smaller than a cell

In a closed room, a pocket of air that the geometry joins to the room through
a gap thinner than the grid is added to the air. It is joined by links.

The conductance comes from a potential flow on a fine grid with cells
$h_f = h / F$, $F = \max(8, \lceil h / 6\,\text{mm} \rceil)$, rounded up to an
even number. The code solves

$$
\nabla^2 v = 0 \quad \text{in the fine air of the solid cells}, \qquad
v = +\tfrac{1}{2} \text{ on the room side}, \quad v = -\tfrac{1}{2} \text{ on the pocket side}.
$$

A fine cell within $h_f/2$ of a triangle is solid. The flux $G$ through the
fine faces (the mean of both sides) is a conductance in fine face units. A
coarse face of side $h$ has the conductance $h$ (area over length), a fine face
$h_f$. So in coarse face units $w_h = G / F$. The code solves at $h_f$ and
$2h_f$ and extrapolates, because the fine rule narrows each channel by about
one fine cell:

$$
w = \operatorname{clip}\left(2 w_{h} - w_{2h},\ w_h,\ 1.5\, w_h\right).
$$

The total $w$ is shared between pairs of mouth cells $(a, b)$ by an entropic
optimal transport plan $P_{ab}$ of their fluxes (Sinkhorn iterations,
regularisation $2h^2$), so $w_{ab} = w P_{ab}$. Each pair is a symmetric link
in the general update:

$$
p_a^{n+1} \mathrel{+}= \frac{\lambda^2 w_{ab}}{\delta_a}\left(p_b^n - p_a^n\right),
\qquad
p_b^{n+1} \mathrel{+}= \frac{\lambda^2 w_{ab}}{\delta_b}\left(p_a^n - p_b^n\right).
$$

The linear system is solved by a flexible conjugate gradient with an
aggregation multigrid preconditioner (K-cycle).

Code: `subcell.open_pockets`, `subcell.pocket_links`, `subcell.channel_flux`,
`subcell._fcg`, `subcell._kcycle`, `subcell._sinkhorn_plan`,
`FdtdGrid.__init__` (`extra_links`).

References for this part: {ref}`bib-fdtd`, {ref}`bib-numerics`.

## 2. Geometrical solver

The geometrical solver works with energies per octave band $b$, from 125 Hz to
8 kHz. In its convention, the direct sound at distance $d$ has the energy
$1/d^2$, so its amplitude is $1/d$. The air term is
$m_b = \frac{\ln 10}{10}\, \alpha_{air,b}$, with $\alpha_{air,b}$ in dB/m.

### Direct sound

$$
A_b = \frac{\sqrt{\tau_b\, e^{-m_b d}}}{d},
$$

where $\tau_b$ is the product of the transmission factors of the surfaces the
straight path crosses.

Code: `ism.compute_direct`.

### Image sources

The image of a point $\mathbf{x}$ in the plane $\mathbf{n}\cdot\mathbf{x} = d_p$ is
$\mathbf{x}' = \mathbf{x} - 2(\mathbf{n}\cdot\mathbf{x} - d_p)\,\mathbf{n}$.
The code enumerates plane sequences up to order $N_{ISM}$ (`ism_order`, 2 by
default) without immediate repeats. It drops a sequence when the product of
$1 - \alpha - \tau$ falls below $10^{-10}$ in every band.

**Validity and visibility.** Each candidate path is traced back from the
receiver. Each leg must cross its plane between its ends, the first surface
it meets must be a triangle of that plane at the expected distance (within
5 mm), and the last leg to the source must be clear. This checks finite
patches and occlusion in one test.

**Amplitude.** With complex reflection (the default), for a path of length $L$
with reflections at $\mu_k = \cos\theta_k$:

$$
A_b = \frac{\sqrt{e^{-m_b L}}}{L} \prod_k \tilde a_{m_k, b} \left|R_{m_k}(\mu_k, f_b)\right|
\sqrt{\prod_k \left(1 - s_{r,k,b}\right)} .
$$

- $R_m(\mu, f) = \frac{\mu - \gamma_m(f)}{\mu + \gamma_m(f)}$ is the plane-wave
  reflection factor of a locally reacting surface. $\gamma_m$ is a fitted
  admittance (on the material's α, or on its physical model).
- $\tilde a_{m,b} = \sqrt{(1 - \alpha_{m,b}) / (1 - \alpha_{rand}(\gamma_m(f_b)))}$,
  clipped to $[0.25, 4]$, anchors the energy to the tabulated α at each band
  centre.
- The last factor is the **specular share** with size-dependent scattering
  (on by default, below). The rays carry the scattered share, so no energy is
  counted twice.

The phase and the shape between band centres go into a spectral correction
$U(f) = \prod_k \tilde a_k R_k(\mu_k, f) / \operatorname{interp}\left(\prod_k |\tilde a_k R_k|\right)$,
which is 1 in magnitude at the band centres. Without complex reflection, the
product is $\sqrt{\prod_k (1 - \alpha_{m_k,b} - \tau_{m_k,b})}$.

The anchor uses $1 - \alpha$, not $1 - \alpha - \tau$. So with complex
reflection, a material with transmission loses less energy in an image source
than in a ray.

Code: `ism.compute_image_sources`, `ism._validate_path`,
`reflection.build_admittance_table`, `reflection.band_R_mag`,
`reflection.event_reflection_spectrum`, `rbs.weight_image_sources`.

### Size-dependent scattering

The scattering of a reflection combines the roughness of the material,
$s_s$, with the scattering due to the finite size of the surface, $s_d$
(Christensen and Rindel, 2005):

$$
s_r = 1 - (1 - s_d)(1 - s_s), \qquad s_d = 1 - K_w K_l, \qquad K = \min\!\left(1, \frac{f}{f_{lim}}\right),
$$

$$
f_w = \frac{c\, a^*}{2\,(w\cos\theta)^2}, \qquad f_l = \frac{c\, a^*}{2\, l^2}, \qquad
a^* = \frac{d_{in}\, d_{out}}{2\,(d_{in} + d_{out})} .
$$

$l$ and $w$ are the length and width of the surface the triangle belongs to:
the connected patch of coplanar triangles of the same material, with $l$ its
largest extent and $w = \text{area}/l$. $\theta$ is the angle of incidence.

- For an image source, $d_{in}$ is the path length from the source to the
  reflection point and $d_{out}$ the rest of the path.
- For a ray that goes on, $d_{in}$ is the path since its last diffuse
  reflection, and the code takes $d_{out} = d_{in}$, so $a^* = d_{in}/4$.
- For the diffuse rain toward the receiver, $d_{out}$ is the true distance to
  the receiver.

Code: `rbs.s_diffraction`, `rbs.a_star`, `rbs.combine`,
`geometry.surface_dims`, and `rbs_sd` in `native/src/aur_native.cpp`.

### Stochastic rays

**Emission.** $N$ rays (200 000 by default) leave the source in uniform random
directions: $z = 1 - 2u_1$, $\varphi = 2\pi u_2$. Each ray carries the energy
$E_b = 1$, or $Q_b(\theta)$ of the directivity table. Every deposit is
divided by $N$.

**Propagation and reflection.** Over a leg of length $\ell$,
$E_b \leftarrow E_b e^{-m_b \ell}$. At a wall, $E_b \leftarrow E_b (1 - \alpha_b - \tau_b)$.
The transmitted energy is lost (no transmitted ray).

**Diffuse rain.** At each reflection, if the receiver is in front of the
surface and visible from the hit point, the ray deposits the scattered share
in the time bin of $t + d_R/c$:

$$
\Delta H_b = \frac{1}{N}\, E_b\, s_b\, \frac{4\cos\theta_R}{d_R^2}\, e^{-m_b d_R} .
$$

The factor follows from Lambert's law. A surface that scatters the power $P$
gives the intensity $P\cos\theta/(\pi r^2)$, and in the $1/d^2$ convention each
ray carries $4\pi/N$ of the source power.

**Specular detection.** A leg born from a specular reflection deposits its
energy when it passes within $r_d$ of the receiver (`rcv_radius`, 0.3 m):

$$
\Delta H_b = \frac{1}{N}\, E_b\, e^{-m_b t_c}\, \frac{4}{r_d^2}\, w_b ,
$$

where $t_c$ is the distance along the leg to the point closest to the
receiver. At distance $d$, about $N r_d^2/(4d^2)$ rays cross the sphere, so the
expected deposit is $1/d^2$. Purely specular chains of order up to $N_{ISM}$ are
left out, because the image sources hold them.

**Next direction.** With probability $\bar s = \operatorname{mean}_b s_b$ the
ray leaves in a Lambert direction (in the local frame
$(\sqrt{u_1}\cos 2\pi u_2, \sqrt{u_1}\sin 2\pi u_2, \sqrt{1 - u_1})$). Otherwise
it reflects specularly, $\mathbf{d} \leftarrow \mathbf{d} - 2(\mathbf{d}\cdot\mathbf{n})\mathbf{n}$.
With size-dependent scattering, the next specular leg carries the weight
$w_b = (1 - s_b)/(1 - \bar s)$, which makes its detection unbiased per band. The
choice of path itself uses the band mean, so beyond one reflection the
geometry of a band's energy follows the mean scattering, not its own.

**Russian roulette.** When $\max_b E_b < 10^{-6}$, the ray survives with
probability 1/4 and its energy is multiplied by 4. Below $10^{-10}$ it stops.
The number of reflections is capped at
$\max\!\left(n_{cfg}, \min\!\left(2cT / \bar\ell, 20000\right)\right)$, with
$\bar\ell = 4V/S$ the mean free path and $T$ the length of the response.

The tracer also sums the arrival directions of the deposits per bin. They give
the direction of the late field for binaural and Ambisonics synthesis.

Code: `stochastic.trace_python` (reference), the native and CUDA tracers in
`native/src/`, `pipeline.effective_max_bounces`.

### Edge diffraction

First-order diffraction uses the Uniform Theory of Diffraction (Kouyoumjian
and Pathak, 1974). For a wedge with exterior angle $n\pi$, source angle
$\phi'$ and receiver angle $\phi$:

$$
D = \frac{-e^{-j\pi/4}}{2n\sqrt{2\pi k}\,\sin\beta}
\sum_{i=1}^{4} R_i \cot\!\left(\frac{\pi \pm \beta_i}{2n}\right) F\!\left(k L a^{\pm}(\beta_i)\right),
$$

with $\beta_i = \phi \mp \phi'$ and the four sign combinations of the standard
form. $R_i$ is 1 for the two incident terms and the amplitude reflectance
$\sqrt{1 - \alpha - \tau}$ of face 0 or face $n$ for the two reflected terms.
$a^{\pm}(\beta) = 2\cos^2\left((2\pi n N^{\pm} - \beta)/2\right)$, with $N^{\pm}$ the
integer nearest to $(\pm\pi + \beta)/(2\pi n)$. The transition function is

$$
F(X) = 2j\sqrt{X}\, e^{jX} \int_{\sqrt{X}}^{\infty} e^{-j\tau^2}\, d\tau ,
$$

read from a table. The distance parameter is
$L = \frac{s\,s'}{s + s'}\sin^2\beta$, where $s'$ and $s$ are the distances from
the source and to the receiver, and $\beta$ the angle between the ray and the
edge. The diffraction point is the point of the edge with equal angles. The
amplitude of the event is

$$
A_b = \frac{|D(k_b)|}{\sqrt{s'\, s\, (s' + s)}}\, \sqrt{e^{-m_b (s' + s)}} .
$$

The code writes the $\cot$ terms near a shadow or reflection boundary in their
limit form. In an open scene, the paths with a ground reflection before or
after the edge are added, and the event keeps the complex $D$. Paths over two
edges, on request, use the uniform double diffraction coefficient of Albani,
Capolino, Maci and Tiberio (1997). The engine does not use the
Biot-Tolstoy-Medwin or Svensson edge models.

Code: `diffraction.utd_coefficient`, `diffraction.fresnel_F`,
`diffraction.compute_diffraction`, `diffraction.double_coefficient`.

### Air absorption

The attenuation in dB/m follows ISO 9613-1, with $T$ in kelvin, $T_0 = 293.15$ K,
$T_{01} = 273.16$ K, the static pressure $p_a$ and $p_r = 101.325$ kPa:

$$
\begin{aligned}
C &= -6.8346\,(T_{01}/T)^{1.261} + 4.6151, \qquad
h = h_r\, 10^{C}\, \frac{p_r}{p_a}, \\
f_{rO} &= \frac{p_a}{p_r}\left(24 + 4.04\times 10^4\, h\, \frac{0.02 + h}{0.391 + h}\right), \\
f_{rN} &= \frac{p_a}{p_r}\left(\frac{T}{T_0}\right)^{-1/2}
\left(9 + 280\, h\, e^{-4.170\left[(T/T_0)^{-1/3} - 1\right]}\right), \\
\alpha_{air} &= 8.686 f^2 \left[1.84\times10^{-11} \frac{p_r}{p_a}\left(\frac{T}{T_0}\right)^{1/2}
+ \left(\frac{T}{T_0}\right)^{-5/2}
\left(\frac{0.01275\, e^{-2239.1/T}}{f_{rO} + f^2/f_{rO}} + \frac{0.1068\, e^{-3352/T}}{f_{rN} + f^2/f_{rN}}\right)\right].
\end{aligned}
$$

$h_r$ is the relative humidity in percent and $h$ the molar concentration of
water vapour in percent. The code evaluates $\alpha_{air}$ at the octave centre
frequencies, not averaged over each band.

Code: `air.air_attenuation_db_per_m`, `air.air_energy_factor`.

**Inside the bands and above 8 kHz.** The echogram and the events carry
$\alpha_{air}$ at the band centres. The top band of the synthesis runs from
5.7 kHz up to Nyquist, so without a correction every frequency above 8 kHz
decays with the 8 kHz value. At 16 kHz, air absorbs about three times more.
Two options correct this. Both use the ISO 9613-1 formula above, with the
temperature, humidity and pressure of the configuration. Nothing is fitted.

Sound that arrives at time $t$ has travelled $c t$. The late noise of band $b$
is split into twelfth octaves $k$ with centres $f_k$. Each one gets, on top of
the band envelope, the amplitude factor

$$
g_k(t) = \exp\!\left(-\tfrac{1}{2}\,(m(f_k) - m(f_b))\, c\, t\right),
\qquad m(f) = \frac{\ln 10}{10}\,\alpha_{air}(f).
$$

With `air_in_band`, every twelfth octave of every band gets $g_k$. With
`air_above_8k`, only the twelfth octaves of the top band at or above 8 kHz get
it, and the rest of the noise is unchanged. With both, `air_in_band` covers the
noise. An event (direct sound, image source, diffracted path) at time $t$ gets,
above 8 kHz, the factor $10^{-(\alpha_{air}(f) - \alpha_{air}(8\,\text{kHz}))\, c t / 20}$
on its spectrum, the absorption over its own path that its band amplitudes
miss. `air_above_8k` applies this to the events. The noise is matched to the
echogram before the factors are applied, so they act on top of the matched
envelope.

Code: `air.air_subbands`, `air.masked_noise`, `air.event_air_db_per_s`,
`pipeline.synthesis_air_model`.

### Speed of sound

By default (`air_cramer`), the speed of sound comes from Cramer (1993), with
$t$ in °C, $p$ in Pa, the mole fractions $x_w$ (water vapour) and $x_c = 0.0004$
(CO2):

$$
\begin{aligned}
c ={}& a_0 + a_1 t + a_2 t^2 + (a_3 + a_4 t + a_5 t^2)\, x_w + (a_6 + a_7 t + a_8 t^2)\, p \\
&+ (a_9 + a_{10} t + a_{11} t^2)\, x_c + a_{12} x_w^2 + a_{13} p^2 + a_{14} x_c^2 + a_{15}\, x_w\, p\, x_c ,
\end{aligned}
$$

with Cramer's coefficients $a_0 = 331.5024$ to $a_{15} = 0.000486$ (listed in
`air._CRAMER`). The water-vapour fraction is
$x_w = \frac{h_r}{100} f_e\, \frac{p_{sv}}{p}$, with the saturation pressure
$p_{sv} = \exp(1.2378847\times10^{-5}\,T^2 - 1.9121316\times10^{-2}\,T + 33.93711047 - 6.3431645\times10^{3}/T)$
and the enhancement factor $f_e = 1.00062 + 3.14\times10^{-8} p + 5.6\times10^{-7} t^2$
(Davis, 1992). At 20 °C and 50 % this gives 343.99 m/s. With
`air_cramer=False` the engine uses $c = 331.3 + 0.606\, t$.

Code: `air.speed_of_sound_cramer`, `air.config_speed_of_sound`.

### Impulse response synthesis

**Events.** Each event (direct sound, image source, diffracted path) has band
amplitudes $A_b$. The code interpolates them in $\log f$ to a spectrum, makes a
FIR (129 taps with a Hann window for the head model and mono), and places it
at its arrival time with an exact fractional delay (section 5). Events of
order 0 and 1 and exact events keep a positive polarity. Higher orders get a
random sign, so that their sum does not build up at one frequency.

**Late part.** Per band $b$, the code draws Gaussian white noise $x$ and
filters it with the band mask $M_b$ (section 6, synthesis edges). It then
gives each 1 ms bin $k$ the energy of the stochastic echogram $H_{b,k}$:

$$
g_{b,k} = \sqrt{\frac{H_{b,k}\, F_b}{P_{b,k}}}, \qquad
F_b = \frac{2}{N_{fft}} \sum M_b^2 ,
$$

where $F_b$ is the share of a unit impulse's energy that falls in band $b$ and
$P_{b,k}$ is the noise energy of bin $k$. With `tail_match = "expected"` (the
default), $P_{b,k}$ is the expected noise energy of the bin, its mean over the
whole response. The response then keeps the fluctuations of one realisation of
a diffuse field. With `tail_match = "window"`, $P_{b,k}$ is the noise energy
of the bin averaged over 41 bins around it. The seed of the noise depends on
the source and receiver positions (`tail_seed = "position"`, the default), so
two positions get independent realisations. The gains are interpolated
linearly between bin centres and the bands are summed. The deterministic
events are not in this echogram, so they are not counted twice.

Code: `ir_synthesis.synthesize_binaural`, `ir_synthesis.synthesize_mono`,
`ir_synthesis.synthesize_ambisonic`, `bands.band_energy_fraction`.

References for this part: {ref}`bib-ga`, {ref}`bib-diffraction`,
{ref}`bib-air`, {ref}`bib-numerics`.

## 3. Hybrid joint

### Crossover

The low-pass is a Kaiser-windowed sinc with $N = 2\,\operatorname{round}(3 f_s / f_c) + 1$
taps, centred on $m = 0$:

$$
h_{LP}[m] = \frac{2f_c}{f_s} \operatorname{sinc}\!\left(\frac{2 f_c m}{f_s}\right) w_K[m],
\qquad \sum_m h_{LP}[m] = 1, \qquad h_{HP} = \delta - h_{LP},
$$

with a Kaiser window of $\beta = 8$. Both filters are applied with their delay
$(N - 1)/2$ removed, so they have zero phase, and they sum exactly to one.
The hybrid response is

$$
y = h_{HP} * y_{geo} + h_{LP} * y_{wave} .
$$

For Ambisonics, the wave band goes into W only.

Code: `fdtd.design_crossover`, `fdtd.fuse_low_high`, `pipeline._fuse_ambi_w`.

### Transition frequency

In automatic mode, the code takes the Schroeder frequency
$f_S = 2000\sqrt{T/V}$ as a floor. $T$ is an Eyring estimate (from the mean α
at 500 Hz and 1 kHz) plus a flight time term, and $V$ is the bounding-box
volume times 0.85. The compute budget $B$ (40 billion cell updates) gives a
cell size and a frequency:

$$
h^* = \left(\frac{1.3\, V\, T_{IR}\, c}{\lambda B}\right)^{1/4}, \qquad
f_B = \frac{c}{13.5\, h^*}, \qquad
f_c = \operatorname{clip}\left(\max\left(f_S, \min(f_B, f_{c,max})\right), 60, f_{c,max}\right),
$$

with $f_{c,max} = 1$ kHz by default and $T_{IR}$ the length of the response.

Code: `fdtd.auto_crossover`, `pipeline.eyring_time_hint`, `pipeline.low_band_setup`.

### Levels between the solvers

Both solvers use the same convention: a direct sound of amplitude $1/d$
after $d/c$. So the two bands join without a gain.

G and SPL need the energy per octave. For a band whose centre is at most
$2 f_c$, the code takes

$$
E_b = E_{wave,b} + E_{echo,b}\, S_{HP,b}, \qquad
E_{wave,b} = \frac{\| \mathcal{O}_b (h_{LP} * y_{wave}) \|^2}{\| \mathcal{O}_b\, \delta \|^2}, \qquad
S_{HP,b} = \frac{\| \mathcal{O}_b\, h_{HP} \|^2}{\| \mathcal{O}_b\, \delta \|^2}.
$$

$\mathcal{O}_b$ is the true octave filter of section 6. $E_{echo,b}$ is the total
energy of the echogram (stochastic part plus deterministic events). The code
never takes the geometrical part from its synthesised noise, whose energy at
125 Hz varies by ±1.6 dB between realisations. Above $2 f_c$,
$E_b = E_{echo,b}$. Then

$$
G_b = 10 \log_{10} E_b + 20, \qquad L_{p,b} = L_{1m,b} + 10 \log_{10} E_b ,
$$

where $L_{1m,b}$ is the source level at 1 m in that band. In wave-only mode,
$E_b = E_{wave,b}$, and only the octaves whose upper edge $\sqrt{2} f_b$ is below
$f_c$ hold a result.

Code: `pipeline.hybrid_level_shift_db`, `level.level_stats`,
`level.strength_g`, `rirmetrics.strength_db`, `pipeline.wave_bands`.

### Parameters per band

T20, T30, EDT, C50, C80, D50 and Ts come from the omnidirectional response
(Ambisonics W when it exists, else the mean of the ears) in true octaves
(section 6). G and SPL come from the energies above.

References for this part: Schroeder (1996) and Eyring (1930) in
{ref}`bib-ga`, ISO 3382-1 in {ref}`bib-standards`.

## 4. Materials

All models use $\rho_0 = 1.204$ kg/m³, $c_0 = 343$ m/s and $Z_0 = \rho_0 c_0$.
Each porous model gives a characteristic impedance $Z_c$ and a wavenumber $k$,
with $\operatorname{Im} k \le 0$ for a decaying wave.

### Porous models

**Delany and Bazley** (1970), with $X = 1000 f/\sigma$. Here $\sigma$ is in Pa·s/m², and the
factor 1000 gives the original cgs form:

$$
Z_c = Z_0\left(1 + 9.08 X^{-0.75} - j\, 11.9 X^{-0.73}\right), \qquad
k = \frac{\omega}{c_0}\left(1 + 10.8 X^{-0.70} - j\, 10.3 X^{-0.59}\right).
$$

**Miki** (1990), with $X = f/\sigma$:

$$
Z_c = Z_0\left(1 + 0.070 X^{-0.632} - j\, 0.107 X^{-0.632}\right), \qquad
k = \frac{\omega}{c_0}\left(1 + 0.109 X^{-0.618} - j\, 0.160 X^{-0.618}\right).
$$

**Johnson-Champoux-Allard**, with porosity $\phi$, tortuosity $\alpha_\infty$,
viscous and thermal lengths $\Lambda$ and $\Lambda'$, viscosity $\eta$, Prandtl
number $Pr$, $\gamma_a = 1.4$ and $P_0 = 101325$ Pa:

$$
\tilde\rho = \frac{\alpha_\infty \rho_0}{\phi}\left[1 + \frac{\sigma\phi}{j\omega\rho_0\alpha_\infty}
\sqrt{1 + j\omega\, \frac{4\alpha_\infty^2 \eta \rho_0}{\sigma^2 \Lambda^2 \phi^2}}\right],
$$

$$
\tilde K = \frac{\gamma_a P_0/\phi}{\gamma_a - (\gamma_a - 1)\left[1 + \frac{8\eta}{j\omega\rho_0 Pr \Lambda'^2}
\sqrt{1 + j\omega\, \frac{\rho_0 Pr \Lambda'^2}{16\eta}}\right]^{-1}},
\qquad Z_c = \sqrt{\tilde\rho \tilde K}, \qquad k = \omega\sqrt{\tilde\rho/\tilde K}.
$$

The engine also has the four-parameter model and the variable porosity model
of Attenborough for outdoor grounds. See {doc}`outdoor-ground`.

Code: `poromat.delany_bazley`, `poromat.miki`, `poromat.jca`,
`poromat.four_parameter`, `poromat.variable_porosity`.

### Layers and sheets

A stack is a product of transfer matrices, front to back. A fluid layer of
thickness $d$, at incidence $\theta$, uses $k_z = \sqrt{k^2 - k_x^2}$ with
$k_x = (\omega/c_0)\sin\theta$ and $\omega\tilde\rho = Z_c k$:

$$
T = \begin{pmatrix} \cos k_z d & j\,\omega\tilde\rho\, \dfrac{\sin k_z d}{k_z} \\
j\, \dfrac{k_z \sin k_z d}{\omega\tilde\rho} & \cos k_z d \end{pmatrix}.
$$

A thin sheet is a series impedance, $T = \begin{pmatrix} 1 & Z_p \\ 0 & 1 \end{pmatrix}$:

- limp panel: $Z_p = j\omega m + r + K/(j\omega)$, valid below coincidence,
- resistive screen: $Z_p = r + j\omega m$,
- perforated plate (holes of diameter $d_h$, thickness $t$, open area $\phi$):
  $Z_p = \left[\sqrt{8\eta\rho_0\omega}\,(1 + t/d_h) + j\omega\rho_0 (t + \delta d_h)\right]/\phi$,
  with $\delta = 0.85\,(1 - 1.13\sqrt\phi - 0.09\phi + 0.27\phi^{1.5})$,
- slotted plate (slots of width $w_s$):
  $Z_p = \left[\tfrac{1}{2}\sqrt{2\eta\rho_0\omega}\,(4 + 2t/w_s) + j\omega\rho_0 t_e\right]/\phi$,
  $t_e = t - \frac{2w_s}{\pi}\ln\sin\frac{\pi\phi}{2}$,
- micro-perforated plate (Maa, 1998), with $x = d_h\sqrt{\omega\rho_0/(4\eta)}$:
  $Z_p = \frac{32\eta t}{\phi d_h^2}\left[\sqrt{1 + \frac{x^2}{32}} + \frac{\sqrt 2}{32}\frac{x d_h}{t}\right]
  + j\frac{\omega\rho_0 t}{\phi}\left[1 + \frac{1}{\sqrt{9 + x^2/2}} + 0.85\frac{d_h}{t}\right]$.

With a rigid backing, $Z_s = T_{11}/T_{21}$ of the product. A last layer marked
semi-infinite ends on $Z_t = Z_c k / k_z$, and
$Z_s = (T_{11} Z_t + T_{12})/(T_{21} Z_t + T_{22})$. Then

$$
R(\theta) = \frac{Z_s(\theta)\cos\theta / Z_0 - 1}{Z_s(\theta)\cos\theta / Z_0 + 1}, \qquad
\alpha_{diffuse} = \int_0^1 \left(1 - |R(\mu)|^2\right) 2\mu\, d\mu ,
$$

with 32-point Gauss-Legendre quadrature (extended reaction: $Z_s$ depends on
the angle). The wave band uses the normal admittance
$\gamma(f) = Z_0 / Z_s(f, \theta = 0)$, as a locally reacting wall.

For a panel over a cavity of depth $d_c$, the wave band uses a resonant
section. It starts from
$\gamma_r = \frac{Z_0}{m}\frac{s}{s^2 + (r/m)s + (\rho_0 c_0^2/d_c + K)/m}$
and is fitted to $\gamma$ of the stack.

Code: `poromat._stack_impedance`, `poromat.sheet_impedance`,
`poromat.reflection`, `poromat.alpha_diffuse`, `poromat.gamma_normal`,
`poromat.resonant_sections`.

### Inference from α

A material given only by α per octave gets the physical model that
reproduces it, for the wave band and the complex reflections. The rays keep
the tabulated α. Three families are tried, each with physical bounds:

| Family | Parameters | Bounds |
|---|---|---|
| Porous (Miki) layer over an air gap | $\sigma$, thickness, gap | $2\times10^3$ to $10^6$ Pa·s/m², 5 to 300 mm, 0 to 1000 mm |
| Resistive screen over an air gap | $r$, $m$, gap | 100 to 5000 Pa·s/m, 0.0005 to 0.05 kg/m², 10 to 1000 mm |
| Limp panel over a cavity | $m$, cavity, $Q$ | 2 to 60 kg/m², 25 to 500 mm, 1 to 15 |

The model's α is $\alpha_{rand}(\gamma_{normal})$, the local-reaction Paris
integral of section 1, averaged over 9 points per octave. This is what the
wave grid does with it. The cost is the RMS difference over the octaves. A
coarse grid search is followed by a coordinate descent in log space. The model
is accepted if the RMS error is at most 0.035 overall and 0.03 up to 1 kHz.
No model is inferred when α stays below 0.2 in every band.

Code: `matinfer.infer`, `matinfer.band_alpha`, `matinfer.FAMILIES`.

References for this part: {ref}`bib-materials`, {ref}`bib-textbooks`
(Allard and Atalla, Cox and D'Antonio), {ref}`bib-outdoor`.

## 5. Binaural output and Ambisonics

### Exact fractional delay

An event FIR is placed at the position $\tau f_s = i_0 + \epsilon$ samples,
$0 \le \epsilon < 1$. The code shifts the FIR by a phase ramp in an FFT of
size $N_f$:

$$
\hat h[\kappa] = H[\kappa]\, e^{-j 2\pi \kappa \epsilon / N_f},
$$

and keeps 8 samples of ringing on each side. A two-tap linear interpolation
would low-pass the event (−7.7 dB at 16 kHz for half a sample at 44.1 kHz).

Code: `hrtf.place_fir`.

### Head model and measured HRTFs

The model head has the radius $a = 8.75$ cm. The far ear is delayed by the
Woodworth time difference, and each ear gets the magnitude of the
Brown-Duda head shadow:

$$
\tau = \frac{a}{c}\left(\gamma + \sin\gamma\right), \quad \gamma = |\arcsin(\mathbf{d}\cdot\mathbf{r})|,
\qquad
|H(\omega)| = \frac{\sqrt{\beta^2 + (\alpha_e\omega)^2}}{\sqrt{\beta^2 + \omega^2}}, \quad
\beta = \frac{2c}{a}, \quad \alpha_e = 1 + 0.9\cos\theta_e .
$$

$\mathbf{r}$ points to the right and $\theta_e$ is the angle from the ear axis.
The code uses the shadow magnitude only, as a linear-phase FIR.

With a measured set, the event takes the HRIR of its direction: the three
nearest measured directions, weighted by the inverse of their angle (the
nearest alone if it is within 0.2°). The ear delays are applied separately.

Code: `hrtf.itd_seconds`, `hrtf._shadow_magnitude`, `hrtf.event_fir_pair`,
`hrtf_sofa.HrtfSet.ear_responses`.

### Late binaural tail

Per band, the code draws two filtered noises $n_L$ and $y$ and sets

$$
n_R = \rho_b\, n_L + \sqrt{1 - \rho_b^2}\, y ,
$$

so that the ears have the coherence $\rho_b$. For the model head,
$\rho_b = \sin(k_b d_e)/(k_b d_e)$ with $d_e = 2a$ (two points in a diffuse
field). For a measured set, $\rho_b$ comes from the set itself:

$$
\rho_b = \frac{\sum_f M_b^2 \operatorname{Re} S_{LR}}{\sqrt{\sum_f M_b^2 S_{LL} \sum_f M_b^2 S_{RR}}},
\qquad S_{XY}(f) = \sum_d \Omega_d\, H_X(d, f) H_Y^*(d, f),
$$

where $\Omega_d$ is the solid angle of direction $d$ (from the angle to its 6
nearest neighbours). The gains match the echogram on the mean of the two
ears. The left and right weights follow the mean arrival direction of each bin,
$w_R = \frac{1}{2}(1 + 0.85\, \mathbf{u}\cdot\mathbf{r})$, with amplitude
$\sqrt{2 w}$. With a measured set, each tail is then convolved with a
minimum-phase FIR of the diffuse-field magnitude, $\sqrt{S_{LL}}$ or
$\sqrt{S_{RR}}$.

The wave band has no head. Its two ear probes are spaced so that their
diffuse coherence $\sin(kd)/(kd)$ matches $\rho$ of the set from 100 to 600 Hz
in the least-squares sense (FABIAN: $d = 2 \times 0.167$ m). Without a set,
$d = 2 \times 1.5a$ (Kuhn's low-frequency limit).

Code: `hrtf.late_tail_binaural`, `hrtf.interaural_coherence`,
`hrtf_sofa.HrtfSet.band_coherence`, `hrtf_sofa.HrtfSet.diffuse_field_firs`,
`hrtf_sofa.HrtfSet.wave_ear_half`, `hrtf_sofa.solid_angle_weights`.

### Ambisonics encoding

The channels are real spherical harmonics in ACN order with SN3D
normalisation, $x$ to the front, $y$ to the left, $z$ up. For order 1 they are
$(1, y, z, x)$. For degree $l \ge 3$:

$$
Y_l^m = \sqrt{(2 - \delta_{m0})\frac{(l - |m|)!}{(l + |m|)!}}\, P_l^{|m|}(z)
\begin{cases} \cos |m|\varphi & m \ge 0 \\ \sin |m|\varphi & m < 0 \end{cases}
$$

without the Condon-Shortley phase. An event adds its mono FIR times
$Y(\mathbf{d})$. In the late part, a fraction $a_k$ of the energy of bin $k$
arrives as a plane wave from the mean direction (both smoothed over 21 bins).
The rest is isotropic: a degree-$l$ channel gets independent noise with the
gain $1/\sqrt{2l + 1}$.

Code: `ir_synthesis.sh_sn3d`, `ir_synthesis.synthesize_ambisonic`,
`metrics.smoothed_directions`.

### Binaural decoders

The decoder uses virtual loudspeakers on a Fibonacci sphere: 50 up to order 2,
$3(N + 1)^2$ above. $Y$ is the matrix of their harmonics.

**Dual band** (the engine's default). Below 700 Hz, mode matching:
$D = \operatorname{pinv}(Y^T)$. Above, the same with max-rE weights per degree
$g_l = P_l\!\left(\cos\frac{137.9°}{N + 1.51}\right)$ (exact values for orders 1
and 2). The two are crossed over in $\log_2 f$ with
$x = \operatorname{clip}\left(\log_2(f/700)/0.5 + 0.5, 0, 1\right)$ and the
high-pass weight $\sin^2(\pi x / 2)$. The filter of channel $c$ to ear $e$ is
$F_{c,e} = \sum_s D_{s,c}\, h_{s,e}$.

**MagLS.** Below $f_{cut} = N c / (2\pi a)$, a least-squares fit on the HRTFs:
$D(f) = \operatorname{pinv}(Y)\, H(f)$. Above, the phase is given up for the
magnitude. Going up in frequency,

$$
D(f_\kappa) = \operatorname{pinv}(Y)\left(|H(f_\kappa)|\, e^{j\angle\left(Y D(f_{\kappa-1})\right)}\right).
$$

The common latency is removed before the fit. The fit runs on a 4 times
finer frequency grid and is cut to length with a fade.

**Diffuse-field equalisation** (both decoders). An isotropic field must reach
each ear with the mean power of the HRIRs:

$$
\mathrm{eq}_e(f) = \sqrt{\frac{\left\langle \operatorname{mean}_s |H_{s,e}|^2 \right\rangle_{1/3}}
{\left\langle \sum_c |F_{c,e}|^2 / (2l_c + 1) \right\rangle_{1/3}}},
$$

where $\langle\cdot\rangle_{1/3}$ is a third-octave average.

For the model head, the decoder HRIRs refer the delays to the head centre:
each ear's delay is reduced by $\frac{a}{c}|\mathbf{d}\cdot\mathbf{r}|$. The
delay of the far ear alone has a kink in the median plane, which a low order
cannot follow.

Head tracking rotates the field with a matrix $M$ fitted by least squares so
that $Y(R\mathbf{d}) = Y(\mathbf{d}) M^T$ on a dense set of directions.

Code: `ambidecode.decoder_filters`, `ambidecode.decoder_matrices`,
`ambidecode.max_re`, `ambidecode._magls_spectra`, `ambidecode.hrirs`,
`ambidecode.rotation_matrix`.

References for this part: {ref}`bib-binaural`, Zotter and Frank (2019) in
{ref}`bib-textbooks`.

## 6. Parameters

### Octave filters

All band filters are zero-phase masks in the frequency domain. A band has
the edges $f_{lo} = f_b/\sqrt2$ and $f_{hi} = \sqrt2 f_b$, and raised-cosine power
ramps of relative half-width $\tau = 0.18$:

$$
M(f) = \sqrt{\tfrac{1}{2}\left(1 + \sin\frac{\pi (f - f_{lo})}{2\tau f_{lo}}\right)}
\quad \text{for } |f - f_{lo}| < \tau f_{lo},
$$

and the mirror ramp at $f_{hi}$. The squares of neighbouring masks add up to 1
in their overlap. The signal is padded with one second of zeros, so the
circular convolution does not fold the filter tail back.

- **True octaves** (`rirmetrics.octave_split`) are used for T20, T30, EDT,
  C50, C80, D50, Ts, G and the 63 Hz octave.
- **Synthesis bands** (`bands.band_masks`) stretch the first band down to
  22 Hz and the last up to Nyquist. They serve the noise synthesis and STI.

These are not IEC 61260 filters. The same filters are applied to simulated
and measured responses.

### Decay and energy parameters

The Schroeder curve of a band is

$$
\mathrm{EDC}(t) = 10\log_{10}\frac{\int_t^\infty p^2\, d\tau}{\int_0^\infty p^2\, d\tau}.
$$

The code integrates over the whole response. It does not truncate at the
noise floor and does not compensate for noise (no Lundeby method). A decay
time is $-60/\text{slope}$ of a least-squares line on the EDC between two
levels:

| Parameter | Range of the fit |
|---|---|
| T20 | −5 to −25 dB |
| T30 | −5 to −35 dB |
| EDT | −0.5 to −10 dB |

ISO 3382-1 fits EDT from 0 to −10 dB. The code starts at −0.5 dB. A value
needs at least 10 ms (and 8 samples) inside the range, otherwise it is left
empty.

The onset $t_0$ is the first sample above −20 dB of the broadband peak. With
$e(t) = p_b^2(t)$ from $t_0$ on:

$$
C_{50} = 10\log_{10}\frac{\int_{t_0}^{t_0 + 50\,\text{ms}} e}{\int_{t_0 + 50\,\text{ms}}^\infty e}, \qquad
D_{50} = \frac{\int_{t_0}^{t_0 + 50\,\text{ms}} e}{\int_{t_0}^\infty e}, \qquad
T_s = \frac{\int_{t_0}^\infty (t - t_0)\, e}{\int_{t_0}^\infty e},
$$

and C80 likewise with 80 ms.

**Strength.** For a response in the $1/d$ convention, the code computes

$$
G_b = 10\log_{10}\frac{\|\mathcal{O}_b\, p\|^2}{\|\mathcal{O}_b\, \delta\|^2} + 20 .
$$

A unit impulse is the free field at 1 m, so this equals the ISO 3382-1
definition with the free field at 10 m. In a hybrid run, the reported G comes
from the energies of section 3. SPL is $L_{1m,b} + G_b - 20$. The overall
levels sum the bands with the A and C weightings of IEC 61672-1 at the band
centres.

**Lateral energy.** $J_{LF}$ and $L_J$ use the directional energy of the
geometrical solver. A figure-of-eight points sideways with its null toward the
source. Events weigh $\cos^2$ of their direction. Each bin of the echogram
weighs $a_k (\mathbf{u}_k\cdot\mathbf{l})^2 + (1 - a_k)/3$, with the smoothed
mean direction of section 5. $J_{LF}$ is the ratio of the lateral energy from
5 to 80 ms to the omni energy from 0 to 80 ms. $L_J = 10\log_{10}E_{lat,>80} + 20$.

Code: `rirmetrics.band_metrics`, `rirmetrics.schroeder_db`,
`rirmetrics._rt_from_edc`, `rirmetrics.strength_db`, `parameters.iso3382`,
`parameters.pair_parameters`, `level.dba_total`, `metrics.lateral_metrics`.

The engine also computes parameters directly from the echogram, in
`BakeResult.metrics` (`metrics.compute_metrics`). Those use the same
definitions on 1 ms bins, with EDT from 0 to −10 dB. Their C50, C80, D50 and
Ts are measured from the direct sound.

### Speech transmission index

STI follows the indirect method of IEC 60268-16 (edition 5). Per synthesis
band $b$, the modulation transfer function at the 14 modulation frequencies
$F = 0.63$ to 12.5 Hz (third-octave steps) comes from the squared band
response:

$$
m_b(F) = \frac{\left|\sum_n e_b[n]\, e^{-j 2\pi F n / f_s}\right|}{\sum_n e_b[n]} .
$$

With speech and noise levels, the code applies the noise, the auditory masking
and the reception threshold:

$$
m \leftarrow m\, \frac{I_s}{I_s + I_n}, \qquad
m \leftarrow m\, \frac{I}{I + I_{am} + I_{rt}}, \qquad
I_{am,b} = I_{b-1}\, 10^{L_{a}(L_{b-1})/10},
$$

with the masking slope $L_a$ of Table A.2 and the reception thresholds of
Table A.3. The speech level at the listener is the male speech spectrum at
1 m (60 dB(A) for a normal voice, 66 dB(A) raised) plus $G - 20$. Then

$$
\mathrm{SNR}_{eff} = \operatorname{clip}\left(10\log_{10}\frac{m}{1 - m}, -15, 15\right), \quad
\mathrm{TI} = \frac{\mathrm{SNR}_{eff} + 15}{30}, \quad
\mathrm{STI} = \sum_b \alpha_b \mathrm{MTI}_b - \sum_{b=1}^{6} \beta_b \sqrt{\mathrm{MTI}_b \mathrm{MTI}_{b+1}},
$$

where MTI is the mean TI over the modulation frequencies and $\alpha$, $\beta$
are the male weights of the standard. Background noise can be an NC curve
(ANSI/ASA S12.2) or seven octave levels.

Code: `speech.mtf_from_ir`, `speech.mtf_from_envelope`, `speech.sti`,
`speech.masking_level_db`, `parameters.extra_metrics`.

References for this part: {ref}`bib-parameters`, {ref}`bib-standards`.
