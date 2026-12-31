# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Quantized jax.lax.ragged_dot with quantized back propagation support.

Each group's rows times its own matrix are quantized, forward and backward, as
`dot_general_qt` quantizes a dot of those rows and that matrix alone: every
statistic a scale is taken from is the group's, so a group's result does not
depend on which groups share the call.
"""

import functools

import jax
from jax import numpy as jnp
from qwix._src import interception
from qwix._src.core import dot_general_qt
from qwix._src.core import numerics
from qwix._src.core import qarray
from qwix._src.core import ragged_dot

# A grouped product takes every option a dot_general does.
RaggedDotQtConfig = dot_general_qt.DotGeneralQtConfig

# drhs [G, K, N] = lhs [M, K] @ g [M, N], contracted over each group's rows.
_DRHS_DIMENSION_NUMBERS = jax.lax.RaggedDotDimensionNumbers(
    dot_dimension_numbers=(((0,), (0,)), ((), ())),
    lhs_ragged_dimensions=[0],
    rhs_group_dimensions=[],
)


def _row_groups(group_sizes: jax.Array, rows: int) -> jax.Array:
  """The group of each of `rows` rows, `len(group_sizes)` past the last one."""
  return jnp.searchsorted(
      jnp.cumsum(group_sizes), jnp.arange(rows), side='right'
  )


def _row_blocks(
    group_sizes: jax.Array, rows: int, tile_size: int | float | None
) -> jax.Array:
  """The first row of each row's block: its group, or its tile of the group.

  Args:
    group_sizes: The number of rows of each group.
    rows: The number of rows, those past the groups included.
    tile_size: The rows of a tile, or, a float, one over a group's tiles.

  Returns:
    An index in [0, rows) for each row, the same for the rows of one block.
  """
  index = jnp.arange(rows)
  ends = jnp.cumsum(group_sizes)
  starts = jnp.concatenate([jnp.zeros_like(ends[:1]), ends])
  groups = _row_groups(group_sizes, rows)
  within = index - starts[groups]
  if tile_size is None:
    return index - within
  if isinstance(tile_size, float):
    sizes = jnp.append(group_sizes, 0)[groups]
    tile_size = jnp.maximum(jnp.round(sizes * tile_size).astype(sizes.dtype), 1)
  return index - within % tile_size


def _calibrate_rows(
    rows: jax.Array, how: qarray.HowToQuantize, group_sizes: jax.Array
) -> dict[str, jax.Array]:
  """`qarray.calibrate`, a statistic over rows taken over each group's own.

  Args:
    rows: The array to calibrate, its axis 0 the ragged one.
    how: How to quantize one group's rows.
    group_sizes: The number of rows of each group.

  Returns:
    The statistics, one a row where they are taken over rows, alike for the
    rows of one group, or of one tile of it.
  """
  if 0 in how.channelwise_axes:
    return qarray.calibrate(rows, how)
  each = qarray.HowToQuantize(
      qtype=how.qtype,
      channelwise_axes=(0, *how.channelwise_axes),
      tiled_axes={a: size for a, size in how.tiled_axes.items() if a != 0},
      calibration_method=how.calibration_method,
  )
  calibration = qarray.calibrate(rows, each)
  method = how.calibration_method.lower().split(',')[0]
  if method == 'fixed':  # A constant range, no statistic of the rows.
    return calibration
  count = len(rows)
  blocks = _row_blocks(group_sizes, count, how.tiled_axes.get(0))

  def gathered(reduce, statistic):
    return reduce(statistic, blocks, num_segments=count)[blocks]

  if method == 'rms':
    total = gathered(jax.ops.segment_sum, jnp.square(calibration['absmax']))
    held = gathered(jax.ops.segment_sum, jnp.ones_like(total[:, :1]))
    return {'absmax': jnp.sqrt(total / held)}
  return {
      name: gathered(
          jax.ops.segment_min if name == 'min' else jax.ops.segment_max,
          statistic,
      )
      for name, statistic in calibration.items()
  }


def _quantize(
    array: jax.Array,
    calibration: dict[str, jax.Array],
    qtype: jax.typing.DTypeLike,
    noise_fn: numerics.NoiseFn | None = None,
) -> qarray.QArray:
  scale, zero_point = qarray.compute_scale_zero_point(calibration, qtype)
  return qarray.quantize_with_scale_zero_point(
      array, qtype, scale, zero_point, noise_fn
  )


def _dequantized(array: qarray.MaybeQArray) -> jax.Array:
  """`array`'s values, its scale one a row or a tile of them."""
  return qarray.dequantize(array) if isinstance(array, qarray.QArray) else array


def _how(
    qtype: jax.typing.DTypeLike,
    channelwise_axes: tuple[int, ...],
    contracting_axis: int,
    tile_size: int | float | None,
    calibration_method: str,
) -> qarray.HowToQuantize:
  return qarray.HowToQuantize(
      qtype=qtype,
      channelwise_axes=channelwise_axes,
      tiled_axes={contracting_axis: tile_size} if tile_size else {},
      calibration_method=calibration_method,
  )


# See dot_general_qt_fwd for why interceptions are disabled by hand.
@interception.disable_interceptions
def ragged_dot_qt_fwd(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    lhs_calibration: dict[str, jax.Array] | None,
    rhs_calibration: dict[str, jax.Array] | None,
    config: RaggedDotQtConfig,
    precision: jax.lax.PrecisionLike,
    preferred_element_type: jax.typing.DTypeLike | None,
):
  """Forward pass for ragged_dot_qt custom VJP."""
  lhs_in, rhs_in = lhs, rhs
  if lhs_calibration is not None:
    lhs = _quantize(lhs, lhs_calibration, config.lhs_qtype)
  if rhs_calibration is not None:
    rhs = _quantize(rhs, rhs_calibration, config.rhs_qtype)
  primal_out = ragged_dot.ragged_dot(
      lhs, rhs, group_sizes, precision, preferred_element_type
  )
  return primal_out, (
      lhs_in,
      rhs_in,
      lhs,
      rhs,
      group_sizes,
      lhs_calibration,
      rhs_calibration,
      config,
  )


def ragged_dot_qt_bwd(
    precision: jax.lax.PrecisionLike,
    preferred_element_type: jax.typing.DTypeLike | None,
    residuals,
    g: jax.Array,
):
  """Backward pass for ragged_dot_qt custom VJP."""
  (
      lhs_in,
      rhs_in,
      lhs,
      rhs,
      group_sizes,
      lhs_calibration,
      rhs_calibration,
      config,
  ) = residuals
  residual = dot_general_qt.get_residual_for_backward

  # dlhs: [M, K] = g [M, N] @ rhs [G, K, N], contracted over N.
  g_for_dlhs, y = g, residual(config, rhs_in, rhs)
  if config.dlhs_grad_qtype and numerics.should_quantize(g.dtype):
    if isinstance(y, qarray.QArray):
      # The matrix's scale moves to g, as in dot_general_qt_bwd: each row takes
      # its group's.
      assert y.zero_point is None and y.qtype == y.qvalue.dtype
      groups = jnp.minimum(_row_groups(group_sizes, len(g)), len(rhs_in) - 1)
      g_for_dlhs = g * y.scale[groups if len(y.scale) > 1 else 0 * groups, 0]
      y = y.qvalue
    how = _how(
        config.dlhs_grad_qtype,
        () if config.dlhs_grad_disable_channelwise_axes else (0,),
        1,
        config.dlhs_tile_size,
        config.dlhs_grad_calibration_method,
    )
    g_for_dlhs = _quantize(
        g_for_dlhs,
        _calibrate_rows(g_for_dlhs, how, group_sizes),
        config.dlhs_grad_qtype,
        config.dlhs_stochastic_rounding_noise_fn,
    )
  if (
      isinstance(y, jax.Array)
      and config.dlhs_residual_qtype
      and numerics.should_quantize(y.dtype)
  ):
    y = qarray.quantize(
        y,
        _how(
            config.dlhs_residual_qtype,
            (0,) if config.dlhs_residual_disable_channelwise_axes else (0, 1),
            2,
            config.dlhs_tile_size,
            config.dlhs_residual_calibration_method,
        ),
    )
  # Transpose rhs as chlo.ragged_dot supports limited DimensionNumbers variants.
  dlhs = ragged_dot.ragged_dot(
      g_for_dlhs,
      y.swapaxes(1, 2),
      group_sizes,
      precision=precision,
      preferred_element_type=preferred_element_type,
  ).astype(lhs_in.dtype)

  # drhs: [G, K, N] = lhs [M, K] @ g [M, N], contracted over a group's rows.
  g_for_drhs, y = g, residual(config, lhs_in, lhs)
  if config.drhs_grad_qtype and numerics.should_quantize(g.dtype):
    if isinstance(y, qarray.QArray):
      assert y.zero_point is None and y.qtype == y.qvalue.dtype
      g_for_drhs = g * y.scale
      y = y.qvalue
    how = _how(
        config.drhs_grad_qtype,
        () if config.drhs_grad_disable_channelwise_axes else (1,),
        0,
        config.drhs_tile_size,
        config.drhs_grad_calibration_method,
    )
    g_for_drhs = _quantize(
        g_for_drhs,
        _calibrate_rows(g_for_drhs, how, group_sizes),
        config.drhs_grad_qtype,
        config.drhs_stochastic_rounding_noise_fn,
    )
  if (
      isinstance(y, jax.Array)
      and config.drhs_residual_qtype
      and numerics.should_quantize(y.dtype)
  ):
    how = _how(
        config.drhs_residual_qtype,
        () if config.drhs_residual_disable_channelwise_axes else (1,),
        0,
        config.drhs_tile_size,
        config.drhs_residual_calibration_method,
    )
    y = _quantize(
        y, _calibrate_rows(y, how, group_sizes), config.drhs_residual_qtype
    )
  # Both scales run along the contracted rows, so each value takes its own
  # before the sum, which XLA fuses into the product.
  y, g_for_drhs = _dequantized(y), _dequantized(g_for_drhs)
  drhs = ragged_dot.ragged_dot_general(
      y.astype(jnp.promote_types(y.dtype, g_for_drhs.dtype)),
      g_for_drhs,
      group_sizes,
      dimension_numbers=_DRHS_DIMENSION_NUMBERS,
      precision=precision,
      preferred_element_type=preferred_element_type,
  ).astype(rhs_in.dtype)

  if not config.disable_gradient_clipping:
    if lhs_calibration is not None:
      dlhs = qarray.clip_gradient_to_calibration(
          dlhs, lhs_in, lhs_calibration, config.lhs_calibration_method
      )
    if rhs_calibration is not None:
      drhs = qarray.clip_gradient_to_calibration(
          drhs, rhs_in, rhs_calibration, config.rhs_calibration_method
      )

  return dlhs, drhs, None, None, None, None


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7))
def ragged_dot_qt_fwd_bwd(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    lhs_calibration: dict[str, jax.Array] | None,
    rhs_calibration: dict[str, jax.Array] | None,
    config: RaggedDotQtConfig,
    precision: jax.lax.PrecisionLike,
    preferred_element_type: jax.typing.DTypeLike | None,
) -> jax.Array:
  """ragged_dot custom VJP."""
  result, _ = ragged_dot_qt_fwd(
      lhs,
      rhs,
      group_sizes,
      lhs_calibration,
      rhs_calibration,
      config,
      precision,
      preferred_element_type,
  )
  return result


ragged_dot_qt_fwd_bwd.defvjp(ragged_dot_qt_fwd, ragged_dot_qt_bwd)


def ragged_dot_qt(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    config: RaggedDotQtConfig,
    precision: jax.lax.PrecisionLike = None,
    preferred_element_type: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  """Quantized ragged_dot with backpropagation support.

  Args:
    lhs: The rows, [M, K], each group's together, in the groups' order.
    rhs: The groups' matrices, [G, K, N].
    group_sizes: The number of rows of each group, [G].
    config: How `dot_general_qt` would quantize one group's rows and matrix.
    precision: The precision of the products.
    preferred_element_type: The dtype the products accumulate and return in.

  Returns:
    Each row times its group's matrix, [M, N].
  """
  lhs_calibration = rhs_calibration = None
  if config.lhs_qtype and numerics.should_quantize(lhs.dtype):
    how = _how(
        config.lhs_qtype,
        () if config.lhs_disable_channelwise_axes else (0,),
        1,
        config.tile_size,
        config.lhs_calibration_method,
    )
    lhs_calibration = _calibrate_rows(lhs, how, group_sizes)
    if config.lhs_collect_quant_stat:
      lhs_calibration = config.lhs_collect_quant_stat(lhs_calibration)
  if config.sparsity_rule is not None:
    rhs = qarray.sparsify(rhs, config.sparsity_rule)
  if config.rhs_qtype and numerics.should_quantize(rhs.dtype):
    how = _how(
        config.rhs_qtype,
        (0,) if config.rhs_disable_channelwise_axes else (0, 2),
        1,
        config.tile_size,
        config.rhs_calibration_method,
    )
    rhs_calibration = qarray.calibrate(rhs, how)
    if config.rhs_collect_quant_stat:
      rhs_calibration = config.rhs_collect_quant_stat(rhs_calibration)
  return ragged_dot_qt_fwd_bwd(
      lhs,
      rhs,
      group_sizes,
      lhs_calibration,
      rhs_calibration,
      config,
      precision,
      preferred_element_type,
  )
