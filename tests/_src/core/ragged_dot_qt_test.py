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

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import numpy as jnp
from qwix._src.core import dot_general_qt
from qwix._src.core import qarray
from qwix._src.core import ragged_dot_qt


def _mae(a, b):
  """Computes mean absolute error normalized by the mean absolute value of a."""
  return jnp.mean(jnp.abs(a - b)) / jnp.mean(jnp.abs(a))


def _fake_quant(array: jax.Array, how: qarray.HowToQuantize) -> jax.Array:
  """Simulates quantization in full precision using STE."""
  if not how.qtype:
    return array
  calibration = qarray.calibrate(array, how)
  scale, zp = qarray.compute_scale_zero_point(calibration, how.qtype)
  q_arr = qarray.quantize_with_scale_zero_point(array, how.qtype, scale, zp)
  dq_arr = qarray.dequantize(q_arr)
  # The straight-through estimator (STE) part
  return array + jax.lax.stop_gradient(dq_arr - array)


def _products(jaxpr) -> list:
  """Every ragged_dot_general of `jaxpr`, of the jaxprs it calls among them."""
  found = []
  for eqn in jaxpr.eqns:
    if eqn.primitive.name == "ragged_dot_general":
      found.append(eqn)
    for param in eqn.params.values():
      for each in param if isinstance(param, (tuple, list)) else (param,):
        inner = getattr(each, "jaxpr", each)
        if hasattr(inner, "eqns"):
          found += _products(inner)
  return found


def ragged_dot_fq(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    config: ragged_dot_qt.RaggedDotQtConfig,
) -> jax.Array:
  """Ragged dot implemented with fake quantization for baseline comparison."""
  lhs_how = qarray.HowToQuantize(qtype=config.lhs_qtype, channelwise_axes=[0])
  rhs_how = qarray.HowToQuantize(
      qtype=config.rhs_qtype, channelwise_axes=[0, 2]
  )
  lhs_fq = _fake_quant(lhs, lhs_how)
  rhs_fq = _fake_quant(rhs, rhs_how)
  return jax.lax.ragged_dot(lhs_fq, rhs_fq, group_sizes)


class RaggedDotQtTest(parameterized.TestCase):
  """Test class for ragged_dot_qt."""

  @parameterized.named_parameters(
      dict(
          testcase_name="fp8",
          lhs_qtype=jnp.float8_e4m3fn,
          rhs_qtype=jnp.float8_e4m3fn,
          expected_mae_fq_out=5e-3,
          expected_mae_fq_dlhs=5e-3,
          expected_mae_fq_drhs=5e-3,
          expected_mae_fp_out=0.02,
          expected_mae_fp_dlhs=0.03,
          expected_mae_fp_drhs=0.03,
      ),
      dict(
          testcase_name="fp8_bwd",
          lhs_qtype=jnp.float8_e4m3fn,
          rhs_qtype=jnp.float8_e4m3fn,
          bwd_qtype=jnp.float8_e4m3fn,
          expected_mae_fq_out=0.025,
          expected_mae_fq_dlhs=0.035,
          expected_mae_fq_drhs=0.045,
          expected_mae_fp_out=0.04,
          expected_mae_fp_dlhs=0.05,
          expected_mae_fp_drhs=0.05,
      ),
      dict(
          testcase_name="int8",
          lhs_qtype=jnp.int8,
          rhs_qtype=jnp.int8,
          expected_mae_fq_out=5e-3,
          expected_mae_fq_dlhs=5e-3,
          expected_mae_fq_drhs=5e-3,
          expected_mae_fp_out=0.02,
          expected_mae_fp_dlhs=0.01,
          expected_mae_fp_drhs=0.01,
      ),
  )
  def test_grad_against_fq_and_fp(
      self,
      lhs_qtype,
      rhs_qtype,
      expected_mae_fq_out,
      expected_mae_fq_dlhs,
      expected_mae_fq_drhs,
      expected_mae_fp_out,
      expected_mae_fp_dlhs,
      expected_mae_fp_drhs,
      bwd_qtype=None,
  ):
    lhs = jax.random.normal(jax.random.key(0), (256, 64), jnp.float32)
    rhs = jax.random.normal(jax.random.key(1), (8, 64, 128), jnp.float32)
    group_sizes = jnp.array([10, 20, 30, 40, 50, 60, 31, 15], jnp.int32)
    config = ragged_dot_qt.RaggedDotQtConfig(
        lhs_qtype=lhs_qtype,
        rhs_qtype=rhs_qtype,
        dlhs_grad_qtype=bwd_qtype,
        drhs_grad_qtype=bwd_qtype,
    )

    loss_fn_qt = lambda l, r: jnp.sum(
        ragged_dot_qt.ragged_dot_qt(l, r, group_sizes, config)
    )
    loss_fn_fq = lambda l, r: jnp.sum(ragged_dot_fq(l, r, group_sizes, config))
    loss_fn_fp = lambda l, r: jnp.sum(jax.lax.ragged_dot(l, r, group_sizes))

    @jax.jit
    def f(lhs, rhs):
      qt_out, (qt_dlhs, qt_drhs) = jax.value_and_grad(
          loss_fn_qt, argnums=(0, 1)
      )(lhs, rhs)
      fq_out, (fq_dlhs, fq_drhs) = jax.value_and_grad(
          loss_fn_fq, argnums=(0, 1)
      )(lhs, rhs)
      fp_out, (fp_dlhs, fp_drhs) = jax.value_and_grad(
          loss_fn_fp, argnums=(0, 1)
      )(lhs, rhs)
      return (
          _mae(qt_out, fq_out),
          _mae(qt_dlhs, fq_dlhs),
          _mae(qt_drhs, fq_drhs),
          _mae(qt_out, fp_out),
          _mae(qt_dlhs, fp_dlhs),
          _mae(qt_drhs, fp_drhs),
      )

    maes = f(lhs, rhs)
    expected_maes = (
        expected_mae_fq_out,
        expected_mae_fq_dlhs,
        expected_mae_fq_drhs,
        expected_mae_fp_out,
        expected_mae_fp_dlhs,
        expected_mae_fp_drhs,
    )
    for x, y in zip(maes, expected_maes):
      self.assertLessEqual(x, y, msg=f"{maes} vs {expected_maes}")

  @parameterized.named_parameters(
      dict(testcase_name="absmax"),
      dict(testcase_name="original_residuals", use_original_residuals=True),
      dict(testcase_name="tiled", tile_size=16, use_original_residuals=True),
      dict(
          testcase_name="clipped",
          lhs_calibration_method="absmax,0.5",
          rhs_calibration_method="absmax,0.5",
      ),
      dict(
          testcase_name="rms",
          lhs_calibration_method="rms,2",
          rhs_calibration_method="rms,2",
      ),
      dict(
          testcase_name="asymmetric",
          lhs_calibration_method="minmax",
          use_original_residuals=True,
      ),
      dict(
          testcase_name="shared_scales",
          lhs_disable_channelwise_axes=True,
          rhs_disable_channelwise_axes=True,
          dlhs_grad_qtype=jnp.int8,
          drhs_grad_qtype=jnp.int8,
          dlhs_grad_disable_channelwise_axes=True,
          drhs_grad_disable_channelwise_axes=True,
      ),
      dict(
          testcase_name="bwd",
          dlhs_grad_qtype=jnp.int8,
          drhs_grad_qtype=jnp.int8,
      ),
      dict(
          testcase_name="bwd_calibrated",
          dlhs_grad_qtype=jnp.int8,
          drhs_grad_qtype=jnp.int8,
          dlhs_grad_calibration_method="rms,3",
          drhs_grad_calibration_method="rms,3",
      ),
      dict(
          testcase_name="bwd_fp8_tiled",
          dlhs_grad_qtype=jnp.float8_e4m3fn,
          drhs_grad_qtype=jnp.float8_e4m3fn,
          drhs_tile_size=8,
      ),
      dict(
          testcase_name="bwd_tile_count",
          dlhs_grad_qtype=jnp.int8,
          drhs_grad_qtype=jnp.int8,
          drhs_tile_size=0.5,
      ),
      dict(
          testcase_name="bwd_tile_zero",
          dlhs_grad_qtype=jnp.int8,
          drhs_grad_qtype=jnp.int8,
          drhs_tile_size=0,
      ),
      dict(
          testcase_name="residuals_quantized_apart",
          use_original_residuals=True,
          dlhs_grad_qtype=jnp.int8,
          drhs_grad_qtype=jnp.int8,
          dlhs_residual_qtype=jnp.int8,
          drhs_residual_qtype=jnp.int8,
      ),
      dict(testcase_name="weight_only", lhs_qtype=None),
      dict(testcase_name="bf16", dtype=jnp.bfloat16, tolerance=2**-6),
  )
  def test_each_group_is_its_own_dot_general(
      self, dtype=jnp.float32, tolerance=1e-5, **options
  ):
    config = ragged_dot_qt.RaggedDotQtConfig(
        **{"lhs_qtype": jnp.int8, "rhs_qtype": jnp.int8, **options}
    )
    # Groups of very different magnitudes, one of no rows, and rows past all.
    sizes = (16, 0, 48, 24)
    rows, padding = sum(sizes), 8
    key = jax.random.split(jax.random.key(0), 3)
    magnitude = jnp.array([1.0, 1.0, 64.0, 1 / 32])
    of = jnp.repeat(jnp.arange(4), jnp.array(sizes))
    lhs = jax.random.normal(key[0], (rows + padding, 64), dtype)
    lhs = lhs.at[:rows].multiply(magnitude[of][:, None].astype(dtype))
    rhs = jax.random.normal(key[1], (4, 64, 32), dtype)
    rhs = rhs * magnitude[::-1, None, None].astype(dtype)
    g = jax.random.normal(key[2], (rows + padding, 32), dtype)
    g = g.at[:rows].multiply(magnitude[of][:, None].astype(dtype))

    @jax.jit
    def grouped(lhs, rhs, sizes):
      out, pull = jax.vjp(
          lambda l, r: ragged_dot_qt.ragged_dot_qt(l, r, sizes, config),
          lhs,
          rhs,
      )
      return out, *pull(g)

    # Jitted as the grouped one is: XLA divides by a scale otherwise there than
    # op by op, which moves a few values to the code beside.
    @jax.jit
    def ungrouped(lhs, rhs, g):
      out, pull = jax.vjp(
          lambda l, r: dot_general_qt.dot_general_qt(
              l, r, (((1,), (0,)), ((), ())), config
          ),
          lhs,
          rhs,
      )
      return out, *pull(g)

    out, dlhs, drhs = grouped(lhs, rhs, jnp.array(sizes, jnp.int32))
    start = 0
    for group, size in enumerate(sizes):
      own = slice(start, start + size)
      start += size
      if not size:
        self.assertEqual(float(jnp.max(jnp.abs(drhs[group]))), 0)
        continue
      alone, expected_dlhs, expected_drhs = ungrouped(
          lhs[own], rhs[group], g[own]
      )
      for name, found, expected in (
          ("out", out[own], alone),
          ("dlhs", dlhs[own], expected_dlhs),
          ("drhs", drhs[group], expected_drhs),
      ):
        self.assertEqual(found.dtype, expected.dtype)
        self.assertLessEqual(_mae(expected, found), tolerance, (name, group))

  def test_a_group_does_not_depend_on_the_others(self):
    config = ragged_dot_qt.RaggedDotQtConfig(
        lhs_qtype=jnp.int8,
        rhs_qtype=jnp.int8,
        dlhs_grad_qtype=jnp.int8,
        drhs_grad_qtype=jnp.int8,
    )
    lhs = jax.random.normal(jax.random.key(0), (32, 16))
    rhs = jax.random.normal(jax.random.key(1), (2, 16, 8))
    sizes = jnp.array([16, 16], jnp.int32)

    @jax.jit
    def grads(lhs, rhs, sizes):
      out, pull = jax.vjp(
          lambda l, r: ragged_dot_qt.ragged_dot_qt(l, r, sizes, config),
          lhs,
          rhs,
      )
      return out, *pull(out)

    both = grads(lhs.at[16:].multiply(1e3), rhs.at[1].multiply(1e3), sizes)
    first = grads(lhs[:16], rhs[:1], sizes[:1])
    self.assertLessEqual(_mae(first[0], both[0][:16]), 1e-6)
    self.assertLessEqual(_mae(first[1], both[1][:16]), 1e-6)
    self.assertLessEqual(_mae(first[2], both[2][:1]), 1e-6)

  @parameterized.named_parameters(
      dict(testcase_name="tiles", drhs_tile_size=6),
      dict(testcase_name="tile_share", drhs_tile_size=0.375),
  )
  def test_rows_out_of_order_tile_in_their_order(self, drhs_tile_size):
    """A group's rows standing out of their tiles' order, on one device or as
    two runs of them on each of two, quantize as the rows in order do on one
    device, forward and backward, with their places in it
    (`rows_ordered_by`); as they stand, a tile holds other rows."""
    config = ragged_dot_qt.RaggedDotQtConfig(
        lhs_qtype=jnp.int8,
        rhs_qtype=jnp.int8,
        dlhs_grad_qtype=jnp.int8,
        drhs_grad_qtype=jnp.int8,
        drhs_tile_size=drhs_tile_size,
    )
    # Two groups of 16 and 8 rows in order; rows 4 to 7 hold a cotangent 1000
    # larger and an input 1000 smaller, every row's sum alike in the matrix's
    # gradient: a tile holding one of them rounds the others' away.
    key = jax.random.split(jax.random.key(0), 3)
    big = jnp.zeros(24).at[4:8].set(1.0)[:, None]
    lhs = jax.random.normal(key[0], (24, 32)) * (1 - big * 0.999)
    rhs = jax.random.normal(key[1], (2, 32, 8))
    g = jax.random.normal(key[2], (24, 8)) * (1 + big * 999)
    # Each device's rows, each group's together: two runs of each group.
    mine = jnp.array([
        [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 20, 21],
        [4, 5, 6, 7, 12, 13, 14, 15, 18, 19, 22, 23],
    ])
    # One device's: each group's rows of both devices together.
    both = jnp.concatenate([mine[0, :8], mine[1, :8], mine[0, 8:], mine[1, 8:]])

    def grads(lhs, rhs, g, sizes):
      out, pull = jax.vjp(
          lambda l, r: ragged_dot_qt.ragged_dot_qt(l, r, sizes, config),
          lhs,
          rhs,
      )
      return out, *pull(g)

    def held(expected, found, rows):
      for name, a, b in zip(("out", "dlhs"), expected, found):
        self.assertLessEqual(_mae(a[rows], b), 1e-6, name)
      self.assertLessEqual(_mae(expected[2], found[2]), 1e-6, "drhs")

    expected = jax.jit(grads)(lhs, rhs, g, jnp.array([16, 8], jnp.int32))
    stood = (lhs[both], rhs, g[both], jnp.array([16, 8], jnp.int32))
    with ragged_dot_qt.rows_ordered_by(both):
      held(expected, jax.jit(grads)(*stood), both)
    self.assertGreater(_mae(expected[2], jax.jit(grads)(*stood)[2]), 1e-2)
    if jax.device_count() < 2:
      return

    mesh = jax.sharding.Mesh(jax.devices()[:2], ("rows",))
    spec = jax.sharding.PartitionSpec

    def body(lhs, rhs, g, ordinals):
      with ragged_dot_qt.rows_split_over(("rows",)):
        with ragged_dot_qt.rows_ordered_by(ordinals[0]):
          out, dlhs, drhs = grads(
              lhs[0], rhs, g[0], jnp.array([8, 4], jnp.int32)
          )
      return out[None], dlhs[None], drhs

    split = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec("rows"), spec(), spec("rows"), spec("rows")),
            out_specs=(spec("rows"), spec("rows"), spec()),
        )
    )
    out, dlhs, drhs = split(lhs[mine], rhs, g[mine], mine)
    held(
        expected,
        (out.reshape(24, -1), dlhs.reshape(24, -1), drhs),
        mine.ravel(),
    )

  @parameterized.named_parameters(
      dict(testcase_name="groups"),
      dict(testcase_name="tiles", drhs_tile_size=12),
      dict(testcase_name="tile_share", drhs_tile_size=0.75),
  )
  def test_a_group_split_over_devices_takes_one_scale(self, **options):
    """A group's rows split over a manual axis, each device holding a share,
    quantize as all of them do on one device, forward and backward, its tiles
    over both shares, one crossing them: the backward, traced past the block,
    reads it as its forward did, and a function jitted outside it is traced
    again within it."""
    if jax.device_count() < 2:
      self.skipTest("needs two devices")
    config = ragged_dot_qt.RaggedDotQtConfig(
        lhs_qtype=jnp.int8,
        rhs_qtype=jnp.int8,
        dlhs_grad_qtype=jnp.int8,
        drhs_grad_qtype=jnp.int8,
        **options,
    )
    # Each device's share: 8 rows of each group, the first's 1000 larger and
    # the second's cotangent 1000 larger, both shares' sums alike in the
    # matrix's gradient: a scale over one share alone rounds the other's away.
    key = jax.random.split(jax.random.key(0), 3)
    lhs = jax.random.normal(key[0], (2, 16, 32)).at[0].multiply(1e3)
    rhs = jax.random.normal(key[1], (2, 32, 8))
    g = jax.random.normal(key[2], (2, 16, 8)).at[1].multiply(1e3)
    sizes = jnp.array([8, 8], jnp.int32)
    mesh = jax.sharding.Mesh(jax.devices()[:2], ("rows",))
    spec = jax.sharding.PartitionSpec

    def body(lhs, rhs, g):
      out, pull = jax.vjp(
          lambda l, r: ragged_dot_qt.ragged_dot_qt(l, r, sizes, config),
          lhs[0],
          rhs,
      )
      # The matrix's gradient, it the same on every device, summed over
      # them, as `jax.lax.ragged_dot`'s is.
      dlhs, drhs = pull(g[0])
      return out[None], dlhs[None], drhs

    def mapped(body):
      return jax.jit(
          jax.shard_map(
              body,
              mesh=mesh,
              in_specs=(spec("rows"), spec(), spec("rows")),
              out_specs=(spec("rows"), spec("rows"), spec()),
          )
      )

    # One device's: each group's rows of both shares together, in order.
    def whole(x):
      return jnp.concatenate([x[0, :8], x[1, :8], x[0, 8:], x[1, 8:]])

    def back(x):
      return jnp.stack([
          jnp.concatenate([x[:8], x[16:24]]),
          jnp.concatenate([x[8:16], x[24:]]),
      ])

    @jax.jit
    def alone(lhs, rhs, g):
      out, pull = jax.vjp(
          lambda l, r: ragged_dot_qt.ragged_dot_qt(
              l, r, jnp.array([16, 16], jnp.int32), config
          ),
          whole(lhs),
          rhs,
      )
      dlhs, drhs = pull(whole(g))
      return back(out), back(dlhs), drhs

    def held(expected, found):
      for name, a, b in zip(("out", "dlhs", "drhs"), expected, found):
        self.assertLessEqual(_mae(a, b), 1e-6, name)

    expected = alone(lhs, rhs, g)
    split = mapped(body)
    apart = split(lhs, rhs, g)
    with ragged_dot_qt.rows_split_over(("rows",)):
      held(expected, split(lhs, rhs, g))
    # Each device's own statistics alone part from them, again outside.
    self.assertGreater(_mae(expected[2], apart[2]), 1e-3)
    self.assertLessEqual(_mae(apart[2], split(lhs, rhs, g)[2]), 0)

    def past(lhs, rhs, g):
      with ragged_dot_qt.rows_split_over(("rows",)):
        out, pull = jax.vjp(
            lambda l, r: ragged_dot_qt.ragged_dot_qt(l, r, sizes, config),
            lhs[0],
            rhs,
        )
      dlhs, drhs = pull(g[0])
      return out[None], dlhs[None], drhs

    held(expected, mapped(past)(lhs, rhs, g))

  @parameterized.named_parameters(
      dict(testcase_name="groups"),
      dict(testcase_name="tiles", drhs_tile_size=16),
      dict(testcase_name="tile_count", drhs_tile_size=0.25),
  )
  def test_verify_jaxpr(self, **options):
    """Int8 training contracts int8 codes in every product, the weight's
    gradient's among them, its blocks' scales taken after the sum."""
    config = ragged_dot_qt.RaggedDotQtConfig(
        lhs_qtype=jnp.int8,
        rhs_qtype=jnp.int8,
        dlhs_grad_qtype=jnp.int8,
        drhs_grad_qtype=jnp.int8,
        **options,
    )

    def loss(lhs, rhs, sizes):
      return jnp.sum(ragged_dot_qt.ragged_dot_qt(lhs, rhs, sizes, config))

    jaxpr = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1)))(
        jax.ShapeDtypeStruct((256, 64), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, 64, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((8,), jnp.int32),
    )
    # A product of ones contracts nothing: it lays each group's scales on its
    # rows (`ragged_dot._apply_group_channelwise_scale`).
    products = [
        eqn
        for eqn in _products(jaxpr.jaxpr)
        if any(
            eqn.invars[0].aval.shape[axis] > 1
            for axis in eqn.params[
                "ragged_dot_dimension_numbers"
            ].dot_dimension_numbers[0][0]
        )
    ]
    self.assertGreaterEqual(len(products), 3)
    for eqn in products:
      self.assertEqual(
          [var.aval.dtype for var in (*eqn.invars[:2], *eqn.outvars)],
          [jnp.int8, jnp.int8, jnp.int32],
      )
    # The weight's gradient: a matrix of each group, or of each tile of one.
    self.assertTrue(
        any(eqn.outvars[0].aval.shape[1:] == (64, 128) for eqn in products)
    )

  def test_traced_group_sizes(self):
    lhs = jax.random.normal(jax.random.key(0), (256, 64), jnp.float32)
    rhs = jax.random.normal(jax.random.key(1), (8, 64, 128), jnp.float32)
    config = ragged_dot_qt.RaggedDotQtConfig(
        lhs_qtype=jnp.float8_e4m3fn,
        rhs_qtype=jnp.float8_e4m3fn,
    )

    @jax.jit
    def f(group_sizes):
      return ragged_dot_qt.ragged_dot_qt(lhs, rhs, group_sizes, config)

    group_sizes = jnp.array([10, 20, 30, 40, 50, 60, 31, 15], jnp.int32)
    out = f(group_sizes)

    self.assertEqual(out.shape, (256, 128))


if __name__ == "__main__":
  absltest.main()
