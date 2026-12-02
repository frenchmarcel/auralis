# API reference

This page lists the main classes and functions of `auralis.engine`. It is
built from the docstrings in the code.

## Running a simulation

```{eval-rst}
.. autoclass:: auralis.engine.pipeline.BakeConfig
   :no-members:

.. autoclass:: auralis.engine.pipeline.BakeResult
   :no-members:

.. autoclass:: auralis.engine.pipeline.SourceDef
   :no-members:

.. autoclass:: auralis.engine.pipeline.ReceiverDef
   :no-members:

.. autofunction:: auralis.engine.pipeline.bake

.. autofunction:: auralis.engine.pipeline.bake_pair

.. autofunction:: auralis.engine.pipeline.precompute_low_bands

.. autofunction:: auralis.engine.pipeline.source_low_bands

.. autofunction:: auralis.engine.pipeline.ensemble_low_bands

.. autofunction:: auralis.engine.pipeline.wave_plan

.. autofunction:: auralis.engine.pipeline.reciprocal_low_bands

.. autofunction:: auralis.engine.pipeline.estimate_max_time
```

## Scenes and materials

```{eval-rst}
.. autoclass:: auralis.engine.geometry.SceneData
   :members: from_materials

.. autofunction:: auralis.engine.geometry.make_shoebox

.. autofunction:: auralis.engine.geometry.add_box

.. autofunction:: auralis.engine.geometry.box_triangles

.. autofunction:: auralis.engine.materials.get_preset

.. autofunction:: auralis.engine.project.build_scene

.. autofunction:: auralis.engine.project.build_config
```

## Wave solver

```{eval-rst}
.. autofunction:: auralis.engine.fdtd.run_low_band

.. autofunction:: auralis.engine.fdtd.voxelize

.. autofunction:: auralis.engine.fdtd.design_crossover

.. autofunction:: auralis.engine.fdtd.fuse_low_high

.. autofunction:: auralis.engine.fdtd.surface_taps
```

## Moving sources

```{eval-rst}
.. autoclass:: auralis.engine.motion.Trajectory
   :no-members:

.. autoclass:: auralis.engine.motion.MovingSource
   :no-members:

.. autoclass:: auralis.engine.motion.MotionConfig
   :no-members:

.. autofunction:: auralis.engine.motion.render_moving

.. autofunction:: auralis.engine.motion.render_scene_moving
```

## Outdoor propagation

See {doc}`../engine/outdoor-weather`.

```{eval-rst}
.. autoclass:: auralis.engine.weather.SoundSpeedProfile
   :no-members:

.. autofunction:: auralis.engine.weather.linear

.. autofunction:: auralis.engine.weather.logarithmic

.. autofunction:: auralis.engine.weather.piecewise_linear

.. autofunction:: auralis.engine.weather.effective

.. autofunction:: auralis.engine.weather.linear_fit

.. autofunction:: auralis.engine.pe.gfpe

.. autoclass:: auralis.engine.pe.PEResult
   :members: level_re_free_field, level_re_1m

.. autofunction:: auralis.engine.pe.transfer_function

.. autofunction:: auralis.engine.pe.ground_admittance

.. autofunction:: auralis.engine.curved_rays.eigenrays

.. autoclass:: auralis.engine.curved_rays.Eigenray
   :no-members:

.. autofunction:: auralis.engine.curved_rays.pressure
```

## Turbulence

See {doc}`../engine/outdoor-turbulence`.

```{eval-rst}
.. autoclass:: auralis.engine.turbulence.Turbulence
   :no-members:

.. autofunction:: auralis.engine.turbulence.coherence

.. autofunction:: auralis.engine.turbulence.spherical_correlation

.. autofunction:: auralis.engine.turbulence.mean_square_two_path

.. autofunction:: auralis.engine.turbulence.cross_section

.. autofunction:: auralis.engine.turbulence.scattered_floor

.. autofunction:: auralis.engine.turbulence.fluctuation_series

.. autofunction:: auralis.engine.turbulence.render_fluctuating
```

## Parameters

```{eval-rst}
.. autofunction:: auralis.engine.rirmetrics.band_metrics

.. autofunction:: auralis.engine.metrics.compute_metrics

.. autofunction:: auralis.engine.metrics.format_report
```

## Binaural and Ambisonics

```{eval-rst}
.. autofunction:: auralis.engine.ambidecode.decoder_filters

.. autofunction:: auralis.engine.ambidecode.decode

.. autofunction:: auralis.engine.ambidecode.rotation_matrix

.. autofunction:: auralis.engine.ir_synthesis.sh_sn3d
```

## Directivity

```{eval-rst}
.. autoclass:: auralis.engine.directivity.Directivity
   :no-members:

.. autofunction:: auralis.engine.directivity.get_directivity

.. autofunction:: auralis.engine.radiator.cabinet_directivity

.. autofunction:: auralis.engine.radiator.far_field

.. autofunction:: auralis.engine.radiator.sphere_cap_far_field
```

## Audio files

```{eval-rst}
.. autofunction:: auralis.engine.wavio.read_wav

.. autofunction:: auralis.engine.wavio.write_wav

.. autofunction:: auralis.engine.convolve.fft_convolve

.. autofunction:: auralis.engine.convolve.make_test_signal
```
