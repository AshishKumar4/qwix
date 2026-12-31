# Copyright 2024 Google LLC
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

import dataclasses
import inspect

from absl.testing import absltest
from flax import linen as nn
from flax import nnx
import jax
from jax import numpy as jnp
from qwix._src import model as qwix_model
from qwix._src import qconfig
from qwix._src.core import sparsity
from qwix._src.providers import qt
from qwix._src.utils import flax_util


class QtTest(absltest.TestCase):

  def test_bwd_reuse_noise(self):
    """Tests that noise is reused in bwd pass for lhs/rhs."""

    class TestModule(nn.Module):
      provider: qt.QtProvider

      def test_config(self, lhs, rhs):
        return self.provider._create_dot_general_qt_config(
            self.provider._rules[0], "dot_general0", lhs, rhs
        )

    lhs = jnp.ones((2, 3), dtype=jnp.bfloat16)
    rhs = jnp.ones((2, 3), dtype=jnp.bfloat16)

    provider_reuse = qt.QtProvider([
        qt.QtRule(
            bwd_qtype=jnp.int8,
            bwd_stochastic_rounding="low_bit_uniform",
        ),
    ])
    module_reuse = TestModule(provider_reuse)
    rngs = {"stochastic_rounding": jax.random.key(0)}
    config_reuse = module_reuse.apply(
        {}, lhs, rhs, rngs=rngs, method=TestModule.test_config
    )

    self.assertIsNotNone(config_reuse.dlhs_stochastic_rounding_noise_fn)
    self.assertIsNotNone(config_reuse.drhs_stochastic_rounding_noise_fn)
    self.assertIs(
        config_reuse.dlhs_stochastic_rounding_noise_fn,
        config_reuse.drhs_stochastic_rounding_noise_fn,
    )

    shape = (8, 32)
    noise_lhs_reuse = config_reuse.dlhs_stochastic_rounding_noise_fn(shape)
    noise_rhs_reuse = config_reuse.drhs_stochastic_rounding_noise_fn(shape)
    self.assertTrue(jnp.array_equal(noise_lhs_reuse, noise_rhs_reuse))

  def test_srq_jit_grad(self):
    """Test that the grad of SRQ can be taken inside a jitted function."""
    dense = nn.Dense(features=10, param_dtype=jnp.bfloat16)
    qt_provider = qt.QtProvider([
        qconfig.QuantizationRule(
            module_path=".*",
            weight_qtype=jnp.int8,
            act_qtype=jnp.int8,
            act_static_scale=True,
        ),
    ])
    qt_dense = qwix_model.quantize_model(dense, qt_provider)
    model_input = jnp.ones((10, 12), dtype=jnp.bfloat16)
    variables = qt_dense.init(jax.random.key(0), model_input)
    self.assertEqual(
        variables["quant_stats"]["dot_general0_lhs"]["sum_of_absmax"].shape,
        (1, 1),
    )
    self.assertEqual(variables["quant_stats"]["dot_general0_lhs"]["count"], 0)

    @jax.jit
    def jit_apply(variables):
      def loss_fn(params):
        out, new_vars = qt_dense.apply(
            {"params": params, "quant_stats": variables["quant_stats"]},
            model_input,
            mutable="quant_stats",
        )
        return jnp.sum(jnp.abs(out)), new_vars["quant_stats"]

      return jax.value_and_grad(loss_fn, has_aux=True)(variables["params"])

    # Some users prefer frozen dict for variables.
    (loss, quant_stats), unused_grad = jit_apply(nn.FrozenDict(variables))
    self.assertEqual(loss.dtype, jnp.bfloat16)
    # They should have the same structure.
    jax.tree.map(lambda *_: ..., quant_stats, variables["quant_stats"])
    self.assertEqual(quant_stats["dot_general0_lhs"]["count"], 1)

  def test_srq_jit_grad_nnx(self):
    """Test creating and train an SRQ NNX model inside jit."""

    def create_srq_nnx_model(model_input):
      linear = nnx.Linear(12, 10, rngs=nnx.Rngs(0), param_dtype=jnp.bfloat16)
      qt_provider = qt.QtProvider([
          qconfig.QuantizationRule(
              weight_qtype=jnp.int8,
              act_qtype=jnp.int8,
              act_static_scale=True,
          ),
      ])
      return qwix_model.quantize_model(linear, qt_provider, model_input)

    model_input = jnp.ones((9, 12), dtype=jnp.float32)
    qt_linear = nnx.jit(create_srq_nnx_model)(model_input)
    quant_stats = nnx.variables(qt_linear, flax_util.QuantStat)

    # quant_stats should be initialized but empty.
    self.assertLen(quant_stats, 1)
    self.assertEqual(quant_stats["dot_general0_lhs"].value["count"], 0)

    @nnx.jit
    def jit_apply(model, x):
      def loss_fn(model, x):
        out = model(x)
        return jnp.sum(jnp.abs(out))

      return nnx.grad(loss_fn)(model, x)

    jit_apply(qt_linear, model_input)
    quant_stats = nnx.variables(qt_linear, flax_util.QuantStat)

    self.assertNotEmpty(quant_stats)
    self.assertLen(quant_stats, 1)
    self.assertIn("dot_general0_lhs", quant_stats)
    self.assertEqual(
        quant_stats["dot_general0_lhs"].value["sum_of_absmax"].shape, (1, 1)
    )
    self.assertEqual(quant_stats["dot_general0_lhs"].value["count"], 1)

    # Disables quant_stats update and check that quant_stats are not updated.
    act_sum_of_absmax = quant_stats["dot_general0_lhs"].value["sum_of_absmax"]
    qt_linear.set_attributes(
        disable_quant_stats_update=True, raise_if_not_found=False
    )
    jit_apply(qt_linear, model_input)
    quant_stats = nnx.variables(qt_linear, flax_util.QuantStat)

    self.assertEqual(
        quant_stats["dot_general0_lhs"]["sum_of_absmax"], act_sum_of_absmax
    )
    self.assertEqual(quant_stats["dot_general0_lhs"]["count"], 1)

    # Enables quant_stats update and check that quant_stats are updated again.
    qt_linear.set_attributes(
        disable_quant_stats_update=False, raise_if_not_found=False
    )
    jit_apply(qt_linear, model_input)
    quant_stats = nnx.variables(qt_linear, flax_util.QuantStat)

    self.assertNotEqual(
        quant_stats["dot_general0_lhs"]["sum_of_absmax"], act_sum_of_absmax
    )
    self.assertEqual(quant_stats["dot_general0_lhs"]["count"], 2)

  def test_dot_general_with_sparsity(self):
    """Tests that dot_general applies sparsity to rhs."""
    lhs = jnp.ones((1, 4), dtype=jnp.bfloat16)
    rhs = jnp.ones((4, 1), dtype=jnp.bfloat16)

    rule = qt.QtRule(
        weight_qtype=jnp.int8,
        additional_qt_config={
            "sparsity_rule": sparsity.SparsityRule(
                weight_sparsity_n=2,
                weight_sparsity_m=4,
            )
        },
    )
    provider = qt.QtProvider([rule])

    class TestModule(nn.Module):
      provider: qt.QtProvider

      def __call__(self, lhs, rhs):
        dimension_numbers = (((1,), (0,)), ((), ()))
        return self.provider.dot_general(lhs, rhs, dimension_numbers)

    module = TestModule(provider)
    out = module.apply({}, lhs, rhs)

    # 2:4 sparsity means 2 elements non-zero in each block of 4.
    # Since rhs is all ones, sparsifying it will make 2 elements zero.
    # So the dot product of ones(1,4) and sparsified ones(4,1) should be 2.0.
    self.assertEqual(out, jnp.array([[2.0]], dtype=jnp.bfloat16))

  def test_nnx_multi_head_attention_qt_bwd(self):
    rule = qt.QtRule(
        module_path=".*",
        weight_qtype="mxfp4",
        act_qtype="mxfp4",
        bwd_qtype="mxfp4",
        tile_size=32,
        bwd_weight_grad_tile_size=32,
        disable_channelwise_axes=False,
        act_static_scale=False,
        additional_qt_config={
            "dlhs_grad_qtype": "mxfp4",
            "dlhs_tile_size": 32,
            "drhs_grad_qtype": "mxfp4",
            "drhs_tile_size": 32,
        },
    )
    model_input = jnp.ones((2, 32, 64), dtype=jnp.float32)
    mha = nnx.MultiHeadAttention(
        num_heads=4,
        in_features=64,
        qkv_features=128,
        out_features=64,
        rngs=nnx.Rngs(0),
        param_dtype=jnp.float32,
    )
    qt_mha = qwix_model.quantize_model(
        mha,
        qt.QtProvider([rule]),
        model_input,
        decode=False,
    )

    @nnx.jit
    def train_step(model, x):
      def loss_fn(model, x):
        out = model(x, decode=False)
        return jnp.sum(out)

      return nnx.grad(loss_fn)(model, x)

    grads = train_step(qt_mha, model_input)
    self.assertIsNotNone(grads)


  def test_dot_general_forwards_options_it_does_not_implement_unquantized(self):
    # Options a newer JAX passes to dot_general (`reduction_order`, which its
    # jnp.dot and jnp.matmul pass) reach JAX where the call is not quantized.
    class Module(nn.Module):
      provider: qt.QtProvider

      @nn.compact
      def __call__(self, x, y):
        dnums = (((1,), (0,)), ((), ()))
        return self.provider.dot_general(x, y, dnums, reduction_order=None)

    x = jnp.ones((2, 3), dtype=jnp.float32)
    y = jnp.ones((3, 4), dtype=jnp.float32)
    res = Module(qt.QtProvider([])).apply({}, x, y)
    self.assertTrue(jnp.array_equal(res, x @ y))

  def test_quantized_dot_general_refuses_a_reduction_order(self):
    class Module(nn.Module):
      provider: qt.QtProvider

      @nn.compact
      def __call__(self, x, y):
        dnums = (((1,), (0,)), ((), ()))
        return self.provider.dot_general(x, y, dnums, reduction_order="linear")

    provider = qt.QtProvider([qt.QtRule(weight_qtype=jnp.int8)])
    x = jnp.ones((2, 3), dtype=jnp.float32)
    y = jnp.ones((3, 4), dtype=jnp.float32)
    with self.assertRaises(NotImplementedError):
      Module(provider).apply({}, x, y)

  def test_ragged_dot_forwards_its_options_unquantized(self):
    class Module(nn.Module):

      @nn.compact
      def __call__(self, x, y, sizes, **options):
        return jax.lax.ragged_dot(x, y, sizes, **options)

    x = jax.random.normal(jax.random.key(0), (6, 4))
    y = jax.random.normal(jax.random.key(1), (2, 4, 3))
    sizes = jnp.array([2, 4], jnp.int32)
    rule = qt.QtRule(module_path="another", weight_qtype=jnp.int8)
    model = qwix_model.quantize_model(Module(), qt.QtProvider([rule]))
    # The caller's options alone: none, as a JAX without `out_sharding` takes,
    # and a placement where JAX's takes one.
    arms = [{}]
    if "out_sharding" in inspect.signature(jax.lax.ragged_dot).parameters:
      one = jax.sharding.Mesh(jax.devices()[:1], ("one",))
      arms.append({
          "out_sharding": jax.sharding.NamedSharding(
              one, jax.sharding.PartitionSpec()
          )
      })
    for options in arms:
      self.assertTrue(
          jnp.array_equal(
              model.apply({}, x, y, sizes, **options),
              jax.lax.ragged_dot(x, y, sizes),
          )
      )

  def test_ragged_dot_takes_the_whole_rule(self):
    class Module(nn.Module):

      @nn.compact
      def __call__(self, x, y, sizes, **options):
        return jax.lax.ragged_dot(x, y, sizes, **options)

    x = jax.random.normal(jax.random.key(0), (6, 32))
    y = jax.random.normal(jax.random.key(1), (2, 32, 3))
    sizes = jnp.array([2, 4], jnp.int32)
    plain = qt.QtRule(weight_qtype=jnp.int8, act_qtype=jnp.int8)
    settings = {
        "weight_calibration_method": "absmax,0.5",
        "act_calibration_method": "absmax,0.5",
        "tile_size": 8,
        "bwd_qtype": jnp.int8,
        "bwd_calibration_method": "absmax,0.5",
        "bwd_stochastic_rounding": "uniform",
        "disable_channelwise_axes": True,
    }

    def grads(rule):
      model = qwix_model.quantize_model(Module(), qt.QtProvider([rule]))
      out, pull = jax.vjp(
          lambda x, y: model.apply(
              {}, x, y, sizes, rngs={"stochastic_rounding": jax.random.key(2)}
          ),
          x,
          y,
      )
      return jax.tree.leaves((out, pull(out)))

    usual = grads(plain)
    for name, value in settings.items():
      fields = {name: value}
      if name.startswith("bwd_") and name != "bwd_qtype":
        fields["bwd_qtype"] = jnp.int8
        usual_here = grads(dataclasses.replace(plain, bwd_qtype=jnp.int8))
      else:
        usual_here = usual
      changed = grads(dataclasses.replace(plain, **fields))
      self.assertFalse(
          all(jnp.array_equal(a, b) for a, b in zip(usual_here, changed)), name
      )
    model = qwix_model.quantize_model(Module(), qt.QtProvider([plain]))
    placed = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    self.assertTrue(
        jnp.array_equal(
            model.apply({}, x, y, sizes, out_sharding=placed),
            model.apply({}, x, y, sizes),
        )
    )
    with self.assertRaises(NotImplementedError):
      model.apply({}, x, y, sizes, group_offset=jnp.zeros((1,), jnp.int32))

  def test_ragged_dot_static_scales_are_each_groups_own(self):
    class Grouped(nn.Module):

      @nn.compact
      def __call__(self, x, sizes):
        w = self.param("w", nn.initializers.normal(1.0), (3, 16, 8))
        return jax.lax.ragged_dot(x, w, sizes)

    class Alone(nn.Module):

      @nn.compact
      def __call__(self, x):
        w = self.param("w", nn.initializers.normal(1.0), (16, 8))
        return jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())))

    rule = qt.QtRule(
        weight_qtype=jnp.int8, act_qtype=jnp.int8, act_static_scale=True
    )

    def served(module, params, *args):
      """`module`'s result once two calls on `args` collected its statistics,
      and the statistics."""
      model = qwix_model.quantize_model(module, qt.QtProvider([rule]))
      stats = model.init(jax.random.key(1), *args)["quant_stats"]
      for _ in range(2):
        _, held = model.apply(
            {"params": params, "quant_stats": stats},
            *args,
            mutable="quant_stats",
        )
        stats = held["quant_stats"]
      return model.apply({"params": params, "quant_stats": stats}, *args), stats

    # Groups of 16 rows, none and 16, and 8 rows past them.
    sizes = jnp.array([16, 0, 16], jnp.int32)
    x = jax.random.normal(jax.random.key(0), (40, 16))
    params = Grouped().init(jax.random.key(1), x, sizes)["params"]
    out, stats = served(Grouped(), params, x, sizes)
    self.assertEqual(stats["ragged_dot0_lhs"]["sum_of_absmax"].shape, (3, 1))
    # Another group's rows, and those past the groups, a thousand times larger.
    beside, _ = served(Grouped(), params, x.at[16:].multiply(1e3), sizes)
    self.assertTrue(jnp.array_equal(out[:16], beside[:16]))
    # The first group's static scale is a dot_general's over its rows alone.
    alone, _ = served(Alone(), {"w": params["w"][0]}, x[:16])
    self.assertLessEqual(
        float(jnp.max(jnp.abs(out[:16] - alone))),
        1e-3 * float(jnp.max(jnp.abs(alone))),
    )
    # The rows named from the end are the rows.
    rule = dataclasses.replace(rule, act_batch_axes=(-2,))
    from_end, _ = served(Grouped(), params, x, sizes)
    self.assertTrue(jnp.array_equal(from_end, out))
    # Over no rows each row keeps its own: after two calls alike, its scale is
    # the one it reads without a static scale.
    rule = dataclasses.replace(rule, act_batch_axes=(1,))
    per_row, stats = served(Grouped(), params, x, sizes)
    self.assertEqual(stats["ragged_dot0_lhs"]["sum_of_absmax"].shape, (40, 1))
    # Axes a reduction refuses: past the rows' rank, or the rows twice.
    for axes in ((2,), (0, -2)):
      rule = dataclasses.replace(rule, act_batch_axes=axes)
      with self.assertRaises(ValueError):
        served(Grouped(), params, x, sizes)
    rule = dataclasses.replace(rule, act_static_scale=False)
    dynamic = qwix_model.quantize_model(Grouped(), qt.QtProvider([rule]))
    self.assertTrue(
        jnp.array_equal(per_row, dynamic.apply({"params": params}, x, sizes))
    )

  def test_grouped_reads_read_the_rule_as_its_product_does(self):
    rule = qt.QtRule(weight_qtype=jnp.int8, act_qtype=jnp.int8)
    tiled = {"drhs_tile_size": 8, "drhs_residual_qtype": jnp.int8}
    for fields, places, groups in (
        # Each row's scale its own forward and back.
        ({}, False, False),
        ({"bwd_qtype": jnp.int8}, False, True),
        ({"bwd_qtype": jnp.int8, "bwd_weight_grad_tile_size": 8}, True, True),
        ({"bwd_qtype": jnp.int8, "bwd_weight_grad_tile_size": 0}, False, True),
        ({"bwd_weight_grad_tile_size": 8}, False, False),
        ({"disable_channelwise_axes": True}, False, True),
        (
            {
                "act_calibration_method": "fixed,-1,1",
                "disable_channelwise_axes": True,
            },
            False,
            False,
        ),
        (
            {
                "additional_qt_config": {
                    "drhs_tile_size": 8,
                    "drhs_grad_qtype": jnp.int8,
                }
            },
            True,
            True,
        ),
        # The forward's rows quantized again: they reach the backward as
        # values, the rule quantizing no backward.
        ({"additional_qt_config": tiled}, True, True),
        # The forward's quantized rows reused, untiled: no tile, no statistic.
        (
            {
                "additional_qt_config": tiled
                | {"use_original_residuals": False}
            },
            False,
            False,
        ),
        # Tiled along the forward's contraction: values again.
        (
            {
                "tile_size": 8,
                "additional_qt_config": tiled
                | {"use_original_residuals": False},
            },
            True,
            True,
        ),
        # A static scale averaged over the columns' tiles tiles nothing.
        (
            {
                "tile_size": 8,
                "act_static_scale": True,
                "act_batch_axes": (1,),
                "additional_qt_config": tiled
                | {"use_original_residuals": False},
            },
            False,
            False,
        ),
        # A group's static scale comes back to each row at its own shape:
        # the forward's tiles stand.
        (
            {
                "tile_size": 8,
                "act_static_scale": True,
                "act_batch_axes": (0, 1),
                "additional_qt_config": tiled
                | {"use_original_residuals": False},
            },
            True,
            True,
        ),
        # A tile of every column, and a constant range, tile nothing.
        (
            {
                "tile_size": 32,
                "additional_qt_config": tiled
                | {"use_original_residuals": False},
            },
            False,
            False,
        ),
        (
            {
                "tile_size": 8,
                "act_calibration_method": "fixed,-1,1",
                "additional_qt_config": tiled
                | {"use_original_residuals": False},
            },
            False,
            False,
        ),
    ):
      held = qt.QtProvider([])._init_rule(dataclasses.replace(rule, **fields))
      self.assertEqual(
          qt.grouped_reads(held, jnp.float32, 32), (places, groups), fields
      )

  def test_a_quantized_models_jnp_matmul_runs(self):
    # jnp.matmul passes dot_general its own options, which the intercepted
    # provider takes, quantizing as it would a plain dot_general.
    class OpModule(nn.Module):

      @nn.compact
      def __call__(self, x, y):
        return jnp.matmul(x, y)

    qt_mod = qwix_model.quantize_model(
        OpModule(), qt.QtProvider([qt.QtRule(weight_qtype=jnp.int8)])
    )
    x = jnp.ones((2, 3), dtype=jnp.float32)
    y = jnp.ones((3, 4), dtype=jnp.float32)
    self.assertEqual(qt_mod.apply({}, x, y).shape, (2, 4))


if __name__ == "__main__":
  absltest.main()
