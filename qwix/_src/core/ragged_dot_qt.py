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

from collections.abc import Callable, Iterator, Sequence
import contextlib
import contextvars
import dataclasses
import functools
import math
from typing import NamedTuple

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


# A context JAX keys its traces and compiles on: a function jitted outside it
# is traced again within it, its collectives its own.
_ROWS_SPLIT_OVER = contextvars.ContextVar("rows_split_over", default=())


@contextlib.contextmanager
def rows_split_over(axes: Sequence[str]) -> Iterator[None]:
  """Within the block, a grouped product's rows are a device's share of rows
  split over the manual mesh `axes` (in a `jax.shard_map`), a group's rows on
  several devices, in the devices' order along `axes`: every statistic a scale
  is taken from over a group's rows, or over a tile of them, spans every
  device's share, as the product over all of them takes it, a collective over
  `axes` each, forward and backward. A group's tiles are its rows' over every
  device, a tile's size its whole group's where it is a share."""
  token = _ROWS_SPLIT_OVER.set(tuple(axes))
  try:
    yield
  finally:
    _ROWS_SPLIT_OVER.reset(token)


class _Blocks(NamedTuple):
  """A grouped product's blocks of a device's rows, in row order: its groups,
  or the rows of each of a group's tiles it holds.

  Attributes:
    ids: The block of each row, `count` for a row past the groups.
    count: How many blocks there may be, a bound known as the product traces.
    sizes: The rows of each block, none past the last block.
    first: The first row of each block.
    groups: The group of each block, None where each block is its group.
    tiles: The tile of each block among every device's (`rows_split_over`),
      `shared` for a block of no rows; None where each block is its group.
    shared: How many tiles every device's rows may hold together.
  """

  ids: jax.Array
  count: int
  sizes: jax.Array
  first: jax.Array
  groups: jax.Array | None
  tiles: jax.Array | None
  shared: int


class _Places(NamedTuple):
  """Where a grouped product's rows on one device stand among a group's tiles.

  Attributes:
    of: The group of each row, the groups' count for a row past them.
    places: The tile of each row among every device's (`rows_split_over`), its
      group where a group is one tile, `shared` for a row past the groups.
    shared: How many tiles every device's rows may hold together.
    count: How many runs of one tile a device's rows may hold where they stand
      in their tiles' order, a bound known as the product traces.
  """

  of: jax.Array
  places: jax.Array
  shared: int
  count: int


def _places(
    group_sizes: jax.Array,
    rows: int,
    tile_size: int | float | None,
    over: tuple[str, ...],
    ordinals: jax.Array | None = None,
) -> _Places:
  """Each of `rows` rows' tile in `group_sizes`' groups: every `tile_size` rows
  of a group from its first (a float: that share of the group's rows, at least
  one), a group's rows being every device's along `over` (`rows_split_over`),
  taken in their places by `ordinals` (`ragged_dot_qt`'s), else as they stand,
  each device's after those of the devices before it; each row's group where
  there is no tile."""
  groups = len(group_sizes)
  ends = jnp.cumsum(group_sizes)
  starts = ends - group_sizes
  index = jnp.arange(rows)
  of = jnp.searchsorted(ends, index, side='right')
  if tile_size is None:
    return _Places(of, of, groups, groups)
  devices = math.prod(jax.lax.axis_size(axis) for axis in over)
  whole, before = group_sizes, jnp.zeros_like(group_sizes)
  if over:
    # Each device's rows of each group, and those of the devices before this.
    every = jax.lax.all_gather(group_sizes, over).reshape(devices, groups)
    earlier = jnp.arange(devices)[:, None] < jax.lax.axis_index(over)
    whole, before = every.sum(0), jnp.where(earlier, every, 0).sum(0)
  total = rows * devices
  if isinstance(tile_size, float):
    tile = jnp.maximum(jnp.round(whole * tile_size).astype(whole.dtype), 1)
    # A tile of one row holds a share under 1.5 rows, and a wider one, the
    # share rounded, two thirds of it at least: no group has more tiles than
    # 1.5 over the share, one more for the share's float rounding.
    most = math.ceil(1.5 / tile_size) + 1
    shared, mine = groups * most, groups * (most + 1)
  else:
    tile = jnp.full_like(whole, tile_size)
    # A group's last tile is all that may hold fewer rows than a tile.
    shared, mine = groups + total // tile_size, 2 * groups + rows // tile_size
  shared = max(min(shared, total), 1)
  # A device's share of a group's rows meets one tile more than it fills.
  count = max(min(mine if over else shared, rows), 1)
  tiles = (whole + tile - 1) // tile
  row, own = jnp.minimum(of, groups - 1), of < groups
  if ordinals is None:
    rank = before[row] + index - starts[row]
  else:
    rank = _ranks(of, ordinals, whole, over)
  place = jnp.where(
      own, jnp.cumsum(tiles)[row] - tiles[row] + rank // tile[row], shared
  )
  return _Places(of, place, shared, count)


def _ranks(
    of: jax.Array,
    ordinals: jax.Array,
    whole: jax.Array,
    over: tuple[str, ...],
) -> jax.Array:
  """Each row's place among its group's rows on every device along `over`,
  ordered by `ordinals`: the rows' sorted by group, then ordinal, where each
  group's start is its earlier groups' rows (`whole`, each group's)."""
  groups_of, keys = of, ordinals
  if over:
    groups_of = jax.lax.all_gather(of, over, tiled=True)
    keys = jax.lax.all_gather(ordinals, over, tiled=True)
  order = jnp.lexsort((keys, groups_of))
  position = jnp.zeros_like(order).at[order].set(jnp.arange(len(order)))
  if over:
    position = jax.lax.dynamic_slice_in_dim(
        position, jax.lax.axis_index(over) * len(of), len(of)
    )
  first = jnp.cumsum(whole) - whole
  return position - first[jnp.minimum(of, len(whole) - 1)]


def _blocks(
    group_sizes: jax.Array,
    rows: int,
    tile_size: int | float | None,
    over: tuple[str, ...],
) -> _Blocks:
  """The blocks of `rows` rows standing in their tiles' order (`_places`):
  each group, or each run of the rows of one of its tiles."""
  groups = len(group_sizes)
  placed = _places(group_sizes, rows, tile_size, over)
  index = jnp.arange(rows)
  last = max(rows - 1, 0)
  if tile_size is None:
    first = jnp.minimum(jnp.cumsum(group_sizes) - group_sizes, last)
    return _Blocks(placed.of, groups, group_sizes, first, None, None, groups)
  of, place, count = placed.of, placed.places, placed.count
  # A block: each run of rows of one tile.
  ids = jnp.where(
      of < groups,
      jnp.cumsum(jnp.append(True, place[1:] != place[:-1])) - 1,
      count,
  )
  sizes = jax.ops.segment_sum(jnp.ones_like(of), ids, num_segments=count)
  filled = sizes > 0
  return _Blocks(
      ids=ids,
      count=count,
      sizes=sizes.astype(group_sizes.dtype),
      first=jnp.minimum(
          jax.ops.segment_min(index, ids, num_segments=count), last
      ),
      groups=jnp.where(
          filled, jax.ops.segment_max(of, ids, num_segments=count), groups
      ),
      tiles=jnp.where(
          filled,
          jax.ops.segment_max(place, ids, num_segments=count),
          placed.shared,
      ),
      shared=placed.shared,
  )


def _fixed(how: qarray.HowToQuantize) -> bool:
  """Whether `how` calibrates to a constant range, no statistic of the rows."""
  return how.calibration_method.lower().split(',')[0] == 'fixed'


def _calibrate_rows(
    rows: jax.Array,
    how: qarray.HowToQuantize,
    group_sizes: jax.Array,
    over: tuple[str, ...],
    ordinals: jax.Array | None = None,
) -> dict[str, jax.Array]:
  """`qarray.calibrate`, a statistic over rows taken over each group's own.

  Args:
    rows: The array to calibrate, its axis 0 the ragged one.
    how: How to quantize one group's rows.
    group_sizes: The number of rows of each group.
    over: The manual axes a group's rows are split over (`rows_split_over`).
    ordinals: The rows' places in their tiles' order (`ragged_dot_qt`'s).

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
  if _fixed(how):  # A constant range, no statistic of the rows.
    return calibration
  method = how.calibration_method.lower().split(',')[0]
  placed = _places(
      group_sizes, len(rows), how.tiled_axes.get(0), over, ordinals
  )

  def gathered(reduce, across, statistic):
    # A last segment for the rows past the groups.
    held = reduce(statistic, placed.places, num_segments=placed.shared + 1)
    # A group's rows on several devices: its statistic, or its tile's, theirs
    # together.
    if over:
      held = across(held, over)
    return held[placed.places]

  if method == 'rms':
    total = gathered(
        jax.ops.segment_sum, jax.lax.psum, jnp.square(calibration['absmax'])
    )
    held = gathered(
        jax.ops.segment_sum, jax.lax.psum, jnp.ones_like(total[:, :1])
    )
    return {'absmax': jnp.sqrt(total / held)}
  return {
      name: gathered(
          jax.ops.segment_min if name == 'min' else jax.ops.segment_max,
          jax.lax.pmin if name == 'min' else jax.lax.pmax,
          statistic,
      )
      for name, statistic in calibration.items()
  }


@dataclasses.dataclass(frozen=True)
class Grouped:
  """A collector of static statistics a rule averages over a grouped product's
  rows (`act_static_scale`, its batch axes holding the rows'), each group's own
  (`_collected`): `collect` averages a statistic of each group over calls, its
  axis 0 the groups', each row taking its group's back at the shape of its own.
  Any other collector takes the rows' statistics as a dot_general's takes its
  operand's (`Averaged`)."""

  collect: Callable[[dict[str, jax.Array]], dict[str, jax.Array]]

  def __call__(self, calibration: dict[str, jax.Array]) -> dict[str, jax.Array]:
    return self.collect(calibration)


@dataclasses.dataclass(frozen=True)
class Averaged:
  """A collector of static statistics a rule averages over the rows' `axes`,
  the rows' own axis not among them, as a dot_general's takes its operand's:
  each averaged axis of the scale is one."""

  collect: Callable[[dict[str, jax.Array]], dict[str, jax.Array]]
  axes: tuple[int, ...]

  def __call__(self, calibration: dict[str, jax.Array]) -> dict[str, jax.Array]:
    return self.collect(calibration)


def _collected(
    calibration: dict[str, jax.Array],
    group_sizes: jax.Array,
    collect: Callable[[dict[str, jax.Array]], dict[str, jax.Array]],
    over: tuple[str, ...],
) -> dict[str, jax.Array]:
  """`collect`'s running statistics (a rule's static scale), each group's own.

  A call's statistic of a group is the mean of its rows' (`calibration`, one a
  row), as `collect` takes a dot_general's over that group's rows alone, and is
  averaged over the calls the group had rows in: `collect` is handed each
  group's beside whether it had rows (`present`), the two averaged alike, so
  their quotient counts the calls of the group alone. A group that had rows in
  none reads this call's. The statistics are gathered back to the groups' rows;
  a row past them keeps its own.

  Args:
    calibration: The statistics of each row.
    group_sizes: The number of rows of each group.
    collect: What averages a statistic of each group over calls (`Grouped`).
    over: The manual axes a group's rows are split over (`rows_split_over`).

  Returns:
    The statistics of each row, its group's.
  """
  rows = len(next(iter(calibration.values())))
  groups = len(group_sizes)
  of = _places(group_sizes, rows, None, over).of
  sums = {
      name: jax.ops.segment_sum(
          value.astype(jnp.float32), of, num_segments=groups
      )
      for name, value in calibration.items()
  }
  sizes = group_sizes
  if over:  # A group's rows on several devices: its mean over all of them.
    sums, sizes = jax.lax.psum((sums, sizes), over)
  present = (sizes > 0).astype(jnp.float32)[:, None]
  held = jnp.maximum(sizes, 1).astype(jnp.float32)[:, None]
  stated = {name: value / held * present for name, value in sums.items()}
  averaged = dict(collect({**stated, 'present': present}))
  seen = averaged.pop('present')
  ever = seen > 0
  each = {
      name: jnp.where(ever, value / jnp.where(ever, seen, 1), stated[name])
      for name, value in averaged.items()
  }
  group = jnp.minimum(of, groups - 1)
  own = (of < groups)[:, None]
  return {
      name: jnp.where(own, value[group], calibration[name]).astype(
          calibration[name].dtype
      )
      for name, value in each.items()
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


def _tile(tile_size: int | float | None) -> int | float | None:
  """A config's tile size, None for none: a zero tiles nothing, as
  `dot_general` reads it."""
  return tile_size or None


def _how(
    qtype: jax.typing.DTypeLike,
    channelwise_axes: tuple[int, ...],
    contracting_axis: int,
    tile_size: int | float | None,
    calibration_method: str,
) -> qarray.HowToQuantize:
  tile = _tile(tile_size)
  return qarray.HowToQuantize(
      qtype=qtype,
      channelwise_axes=channelwise_axes,
      tiled_axes={} if tile is None else {contracting_axis: tile},
      calibration_method=calibration_method,
  )


def _codes(
    array: qarray.MaybeQArray,
) -> tuple[jax.Array, jax.Array | None] | None:
  """`array`'s codes and their scale, None for codes whose scale moved to the
  other operand, where a product reads the codes as they are; None for values,
  and for codes to dequantize first: those under a zero point, and a qtype a
  product cannot scale on its output, such as nf4."""
  if isinstance(array, qarray.QArray):
    if array.zero_point is not None or not numerics.can_dequant_on_output(
        array.qtype
    ):
      return None
    return array.qvalue, array.scale
  return None if numerics.should_quantize(array.dtype) else (array, None)


def _lhs_how(config: RaggedDotQtConfig) -> qarray.HowToQuantize:
  """How the forward quantizes the rows."""
  return _how(
      config.lhs_qtype,
      () if config.lhs_disable_channelwise_axes else (0,),
      1,
      config.tile_size,
      config.lhs_calibration_method,
  )


def _dlhs_grad_how(config: RaggedDotQtConfig) -> qarray.HowToQuantize:
  """How the rows' gradient quantizes the cotangent."""
  return _how(
      config.dlhs_grad_qtype,
      () if config.dlhs_grad_disable_channelwise_axes else (0,),
      1,
      config.dlhs_tile_size,
      config.dlhs_grad_calibration_method,
  )


def _drhs_grad_how(config: RaggedDotQtConfig) -> qarray.HowToQuantize:
  """How the matrices' gradient quantizes the cotangent."""
  return _how(
      config.drhs_grad_qtype,
      () if config.drhs_grad_disable_channelwise_axes else (1,),
      0,
      config.drhs_tile_size,
      config.drhs_grad_calibration_method,
  )


def _drhs_residual_how(config: RaggedDotQtConfig) -> qarray.HowToQuantize:
  """How the matrices' gradient quantizes the forward's rows again."""
  return _how(
      config.drhs_residual_qtype,
      () if config.drhs_residual_disable_channelwise_axes else (1,),
      0,
      config.drhs_tile_size,
      config.drhs_residual_calibration_method,
  )


def _forward_tiled(config: RaggedDotQtConfig, depth: int) -> bool:
  """Whether the forward's quantized rows of `depth` columns hold tiles of
  them, as `qarray.get_tiled_axes` reads the scale's shape: a constant range is
  the whole tensor's, a static scale a dot_general's way averaged over the
  columns' tiles one (`Averaged`; a group's, `Grouped`, comes back to each row
  at its own shape), and a tile of one column, or of all of them, none."""
  how = _lhs_how(config)
  tile = how.tiled_axes.get(1)
  collect = config.lhs_collect_quant_stat
  averaged = isinstance(collect, Averaged) and 1 in collect.axes
  if tile is None or _fixed(how) or averaged:
    return False
  count = depth // (round(depth * tile) if isinstance(tile, float) else tile)
  return count not in (1, depth)


def _residual_quantized(
    config: RaggedDotQtConfig, dtype: jax.typing.DTypeLike, depth: int
) -> bool:
  """Whether the matrices' gradient quantizes the forward's rows of `dtype`
  and `depth` columns again: they reach it as values
  (`dot_general_qt.get_residual_for_backward`: unquantized, or quantized
  apart from its axes) and a residual qtype is set."""
  if not (config.drhs_residual_qtype and numerics.should_quantize(dtype)):
    return False
  kept = config.lhs_qtype and not (
      config.use_original_residuals
      or _forward_tiled(config, depth)
      or isinstance(config.lhs_qtype, str)
      and config.lhs_qtype in ('mxfp8', 'mxfp4', 'nvfp4')
  )
  return not kept


class Reads(NamedTuple):
  """What a grouped product reads of its rows beside their values (`reads`).

  Attributes:
    places: Each group's tiles of its rows, taken in the order of the rows'
      places (`ragged_dot_qt`'s `ordinals`) where they stand out of it.
    groups: A statistic over each group's rows, a group's every row in one
      product for it to be the group's.
  """

  places: bool
  groups: bool


def reads(
    config: RaggedDotQtConfig, dtype: jax.typing.DTypeLike, depth: int
) -> Reads:
  """What a grouped product of rows of `dtype` and `depth` columns under
  `config` reads of them,
  as its forward and backward quantize them (`Reads`): a tile of a group's
  rows where the matrices' gradient quantizes the cotangent or the forward's
  rows again over one; a statistic over a group's rows where a quantization of
  them takes none a row, and no constant range, or a static scale averages
  each group's (`Grouped`). The cotangent is taken to be of floats."""
  hows = []
  if config.lhs_qtype and numerics.should_quantize(dtype):
    hows.append(_lhs_how(config))
  if config.dlhs_grad_qtype:
    hows.append(_dlhs_grad_how(config))
  if config.drhs_grad_qtype:
    hows.append(_drhs_grad_how(config))
  requantized = _residual_quantized(config, dtype, depth)
  if requantized:
    hows.append(_drhs_residual_how(config))
  grouped = hows and isinstance(config.lhs_collect_quant_stat, Grouped)
  return Reads(
      places=_tile(config.drhs_tile_size) is not None
      and bool(config.drhs_grad_qtype or requantized),
      groups=bool(grouped)
      or any(0 not in how.channelwise_axes and not _fixed(how) for how in hows),
  )


def _rows_product(
    y: qarray.MaybeQArray,
    g: qarray.MaybeQArray,
    group_sizes: jax.Array,
    tile_size: int | float | None,
    over: tuple[str, ...],
    precision: jax.lax.PrecisionLike,
    preferred_element_type: jax.typing.DTypeLike | None,
    ordinals: jax.Array | None = None,
) -> jax.Array:
  """Each group's rows of `y` [M, K] times its rows of `g` [M, N]: [G, K, N].

  Both scales run along the contracted rows, alike over the rows of a block.
  Where both operands are codes of one kind, integers or floats, and the rows
  stand in their tiles' order, each block's codes are contracted as they are
  and its sum takes the block's scales, the blocks of a group then summed, as
  `dot_general` contracts a tiled axis. Otherwise each value takes its scale
  before the sum, which XLA fuses into the product.

  Args:
    y: The residual of the forward's rows.
    g: The cotangent of the forward's result.
    group_sizes: The number of rows of each group.
    tile_size: The rows of each block holding one scale of each operand, of
      a group's (`_tile`; None: the group).
    over: The manual axes a group's rows are split over (`rows_split_over`).
    precision: The precision of the product.
    preferred_element_type: The dtype the product returns in.
    ordinals: The rows' places in their tiles' order, where they stand out of
      it (`ragged_dot_qt`'s).

  Returns:
    The product, each group's matrix.
  """
  y_coded, g_coded = _codes(y), _codes(g)
  if (
      y_coded is None
      or g_coded is None
      or jnp.issubdtype(y_coded[0].dtype, jnp.integer)
      != jnp.issubdtype(g_coded[0].dtype, jnp.integer)
      or (ordinals is not None and tile_size is not None)
  ):
    g = _dequantized(g)
    return ragged_dot.ragged_dot_general(
        _dequantized(y).astype(g.dtype),
        g,
        group_sizes,
        dimension_numbers=_DRHS_DIMENSION_NUMBERS,
        precision=precision,
        preferred_element_type=preferred_element_type,
    )
  (y_codes, y_scale), (g_codes, g_scale) = y_coded, g_coded
  blocks = _blocks(group_sizes, len(y_codes), tile_size, over)
  accumulator, result = qarray.get_accumulator_and_result_type(
      *(
          codes if scale is None else qarray.QArray(codes, scale)
          for codes, scale in (y_coded, g_coded)
      ),
      preferred_element_type=preferred_element_type,
  )
  out = jax.lax.ragged_dot_general(
      y_codes,
      g_codes,
      blocks.sizes,
      _DRHS_DIMENSION_NUMBERS,
      precision=precision,
      preferred_element_type=accumulator,
  )
  # The scales multiply in at least float32, as `ragged_dot_general`'s do.
  wide = jnp.promote_types(result, jnp.float32)

  def each(scale: jax.Array | None) -> jax.Array | None:
    # A scale of every row alike (a fixed range's) is every block's.
    if scale is None:
      return None
    return (scale if len(scale) == 1 else scale[blocks.first]).astype(wide)

  # Each block's scales made apart from the product: XLA then fuses their
  # multiply and the cast into the product's store, where scales it computes
  # beside them keep a whole wide copy of the product.
  y_scale, g_scale = jax.lax.optimization_barrier(
      (each(y_scale), each(g_scale))
  )
  out = out.astype(wide)
  if y_scale is not None:
    out = out * y_scale[:, :, None]
  if g_scale is not None:
    out = out * g_scale[:, None, :]
  if blocks.groups is not None:
    out = jax.ops.segment_sum(
        out, blocks.groups, num_segments=len(group_sizes)
    )
  return out.astype(result)


# See dot_general_qt_fwd for why interceptions are disabled by hand.
@interception.disable_interceptions
def ragged_dot_qt_fwd(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    ordinals: jax.Array | None,
    lhs_calibration: dict[str, jax.Array] | None,
    rhs_calibration: dict[str, jax.Array] | None,
    config: RaggedDotQtConfig,
    precision: jax.lax.PrecisionLike,
    preferred_element_type: jax.typing.DTypeLike | None,
    over: tuple[str, ...],
):
  """Forward pass for ragged_dot_qt custom VJP."""
  del over  # Its statistics' are the caller's (`ragged_dot_qt`).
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
      ordinals,
      lhs_calibration,
      rhs_calibration,
      config,
  )


def ragged_dot_qt_bwd(
    precision: jax.lax.PrecisionLike,
    preferred_element_type: jax.typing.DTypeLike | None,
    over: tuple[str, ...],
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
      ordinals,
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
      groups = jnp.minimum(
          _places(group_sizes, len(g), None, ()).of, len(rhs_in) - 1
      )
      g_for_dlhs = g * y.scale[groups if len(y.scale) > 1 else 0 * groups, 0]
      y = y.qvalue
    how = _dlhs_grad_how(config)
    g_for_dlhs = _quantize(
        g_for_dlhs,
        _calibrate_rows(g_for_dlhs, how, group_sizes, over),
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
  tile = _tile(config.drhs_tile_size)
  g_for_drhs, y = g, residual(config, lhs_in, lhs)
  if config.drhs_grad_qtype and numerics.should_quantize(g.dtype):
    if isinstance(y, qarray.QArray):
      assert y.zero_point is None and y.qtype == y.qvalue.dtype
      g_for_drhs = g * y.scale
      y = y.qvalue
    how = _drhs_grad_how(config)
    g_for_drhs = _quantize(
        g_for_drhs,
        _calibrate_rows(g_for_drhs, how, group_sizes, over, ordinals),
        config.drhs_grad_qtype,
        config.drhs_stochastic_rounding_noise_fn,
    )
  if (
      isinstance(y, jax.Array)
      and config.drhs_residual_qtype
      and numerics.should_quantize(y.dtype)
  ):
    how = _drhs_residual_how(config)
    y = _quantize(
        y,
        _calibrate_rows(y, how, group_sizes, over, ordinals),
        config.drhs_residual_qtype,
    )
  drhs = _rows_product(
      y,
      g_for_drhs,
      group_sizes,
      tile,
      over,
      precision,
      preferred_element_type,
      ordinals,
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

  return dlhs, drhs, None, None, None, None, None


@functools.partial(jax.custom_vjp, nondiff_argnums=(7, 8, 9))
def ragged_dot_qt_fwd_bwd(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    ordinals: jax.Array | None,
    lhs_calibration: dict[str, jax.Array] | None,
    rhs_calibration: dict[str, jax.Array] | None,
    config: RaggedDotQtConfig,
    precision: jax.lax.PrecisionLike,
    preferred_element_type: jax.typing.DTypeLike | None,
    over: tuple[str, ...],
) -> jax.Array:
  """ragged_dot custom VJP."""
  result, _ = ragged_dot_qt_fwd(
      lhs,
      rhs,
      group_sizes,
      ordinals,
      lhs_calibration,
      rhs_calibration,
      config,
      precision,
      preferred_element_type,
      over,
  )
  return result


ragged_dot_qt_fwd_bwd.defvjp(ragged_dot_qt_fwd, ragged_dot_qt_bwd)


def _varying(x: jax.Array) -> frozenset[str]:
  """The manual axes `x` varies over: none outside a shard_map, or under one
  that does not check them."""
  return jax.typeof(x).manual_axis_type.varying


def _varied(x: jax.Array, axes: frozenset[str]) -> jax.Array:
  """`x` varying over `axes` (`jax.lax.pcast`), those it does not already."""
  missing = tuple(sorted(axes - _varying(x)))
  return jax.lax.pcast(x, missing, to='varying') if missing else x


def ragged_dot_qt(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    config: RaggedDotQtConfig,
    precision: jax.lax.PrecisionLike = None,
    preferred_element_type: jax.typing.DTypeLike | None = None,
    ordinals: jax.Array | None = None,
) -> jax.Array:
  """Quantized ragged_dot with backpropagation support.

  Args:
    lhs: The rows, [M, K], each group's together, in the groups' order.
    rhs: The groups' matrices, [G, K, N].
    group_sizes: The number of rows of each group, [G].
    config: How `dot_general_qt` would quantize one group's rows and matrix.
    precision: The precision of the products.
    preferred_element_type: The dtype the products accumulate and return in.
    ordinals: Where a group's rows stand out of the order its tiles take them,
      each row's place in it, [M]: any integers ordering a group's rows, every
      device's of one order under `rows_split_over`. A tile is then every
      tile's rows of a group in that order, wherever they stand, and the
      product of tiled rows takes each row with its tile's scale before the
      sum. None: the rows stand in it, each device's after those before it.

  Returns:
    Each row times its group's matrix, [M, N].
  """
  # Read as the product is traced: its backward, traced later, reads it so.
  over = _ROWS_SPLIT_OVER.get()
  # Under a shard_map that checks how values vary over its manual axes, an
  # operand the same on every device the others vary over enters the product
  # varying over them too, as `jax.lax.ragged_dot`'s own do: its gradient, each
  # device's partial one, is summed over them by that cast's transpose.
  varying = _varying(lhs) | _varying(rhs) | _varying(group_sizes)
  lhs, rhs = (_varied(operand, varying) for operand in (lhs, rhs))
  lhs_calibration = rhs_calibration = None
  if config.lhs_qtype and numerics.should_quantize(lhs.dtype):
    how = _lhs_how(config)
    lhs_calibration = _calibrate_rows(lhs, how, group_sizes, over)
    collect = config.lhs_collect_quant_stat
    if isinstance(collect, Grouped) and not _fixed(how):
      lhs_calibration = _collected(lhs_calibration, group_sizes, collect, over)
    elif collect:
      lhs_calibration = collect(lhs_calibration)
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
      ordinals,
      lhs_calibration,
      rhs_calibration,
      config,
      precision,
      preferred_element_type,
      over,
  )
