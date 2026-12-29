# Copyright 2026 Google LLC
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
import jax
from flax import nnx
from jax import numpy as jnp
from qwix._src import model as qwix_model
from qwix._src import qconfig
from qwix._src.core import qarray
from qwix._src.providers import ptq


class QconfigTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    dim: int = 16

    class MyModel(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.lin1 = nnx.Linear(dim, dim, rngs=rngs)
        self.lin2 = nnx.Linear(dim, dim, rngs=rngs)
        self.layers = nnx.List(
            [nnx.Linear(dim, dim, rngs=rngs) for _ in range(2)]
        )

      def __call__(self, x):
        return self.lin1(x) + self.lin2(x) + sum(l(x) for l in self.layers)

    self.model = MyModel(rngs=nnx.Rngs(0))
    self.x = jnp.ones((1, dim))

  def test_current_rule_reaches_a_nested_provider(self):
    """A provider whose rules match nothing at the current module leaves the
    query to the provider nested under it, as its intercepted ops do."""
    from flax import linen as nn  # pylint: disable=g-import-not-at-top
    from qwix._src.providers import qt  # pylint: disable=g-import-not-at-top

    seen = []

    class Child(nn.Module):

      @nn.compact
      def __call__(self, x):
        seen.append(qconfig.get_current_rule('dot_general'))
        return nn.Dense(4)(x)

    inner = qconfig.QuantizationRule(
        module_path='.*', weight_qtype=jnp.int8, act_qtype=jnp.int8
    )
    child = qwix_model.quantize_model(Child(), qt.QtProvider([inner]))

    class Parent(nn.Module):
      child: nn.Module

      @nn.compact
      def __call__(self, x):
        return self.child(x)

    outer = qconfig.QuantizationRule(
        module_path='no_module', weight_qtype=jnp.int8
    )
    parent = qwix_model.quantize_model(Parent(child), qt.QtProvider([outer]))
    x = jnp.ones((1, 4))
    parent.init(jax.random.key(0), x)
    self.assertNotEmpty(seen)
    self.assertTrue(all(rule is not None for rule in seen))
    self.assertEqual(seen[-1].weight_qtype, jnp.int8)
    self.assertEqual(seen[-1].module_path, '.*')

  def test_rule_at_reads_a_named_modules_rule_counting_no_match(self):
    """`get_rule_at` answers the rule at the module path it names, whichever
    module is current, through the providers' precedence (an outer provider
    matching none of a path leaves it to the one nested under it), and counts
    no rule match; `current_module_path` is the path providers match against."""
    from flax import linen as nn  # pylint: disable=g-import-not-at-top
    from qwix._src.providers import qt  # pylint: disable=g-import-not-at-top

    seen = []

    class Child(nn.Module):

      @nn.compact
      def __call__(self, x):
        path = qconfig.current_module_path()
        seen.append((
            path,
            qconfig.get_rule_at('dot_general', path),
            qconfig.get_rule_at('dot_general', ('other',)),
        ))
        return x

    inner = qconfig.QuantizationRule(
        module_path='.*', weight_qtype=jnp.int8, act_qtype=jnp.int8
    )
    child = qwix_model.quantize_model(Child(), qt.QtProvider([inner]))

    class Parent(nn.Module):
      child: nn.Module

      @nn.compact
      def __call__(self, x):
        return self.child(x)

    other = qconfig.QuantizationRule(module_path='other', weight_qtype=jnp.int4)
    provider = qt.QtProvider([other])
    parent = qwix_model.quantize_model(Parent(child), provider)
    parent.init(jax.random.key(0), jnp.ones((1, 4)))
    self.assertNotEmpty(seen)
    path, here, elsewhere = seen[-1]
    self.assertEqual(path, ('child',))
    # The outer provider matches no `child`: the nested one's rule answers.
    self.assertEqual((here.module_path, here.weight_qtype), ('.*', jnp.int8))
    # The outer provider's own rule answers at the path it matches.
    self.assertEqual(
        (elsewhere.module_path, elsewhere.weight_qtype), ('other', jnp.int4)
    )
    unused = provider.get_unused_rules()
    self.assertEqual([r.module_path for r in unused], ['other'])
    self.assertIsNone(qconfig.get_rule_at('dot_general', ('other',)))

  def _nested_under(self, outer):
    """A Child whose calls note `captured_rules` (or its refusal) and the live
    `get_rule_at` at each of `paths`, quantized by a stock provider matching
    `child`, under a Parent `outer` quantizes, initialized."""
    from flax import linen as nn  # pylint: disable=g-import-not-at-top
    from qwix._src.providers import qt  # pylint: disable=g-import-not-at-top

    paths = (('child',), ('other',), ('custom',), ('stacked',), ('a', 'b'))
    seen = []

    class Child(nn.Module):

      @nn.compact
      def __call__(self, x):
        try:
          captured = qconfig.captured_rules()
        except ValueError as refused:
          captured = refused
        seen.append((
            captured,
            [qconfig.get_rule_at('dot_general', path) for path in paths],
        ))
        return x

    inner = qconfig.QuantizationRule(
        module_path='child', weight_qtype=jnp.int8, act_qtype=jnp.int8
    )
    child = qwix_model.quantize_model(Child(), qt.QtProvider([inner]))

    class Parent(nn.Module):
      child: nn.Module

      @nn.compact
      def __call__(self, x):
        return self.child(x)

    parent = qwix_model.quantize_model(Parent(child), outer)
    parent.init(jax.random.key(0), jnp.ones((1, 4)))
    return paths, seen[-1]

  def _custom_kinds(self):
    """Providers answering `get_rule_at` by a handler of their own: a rule of
    their own at `custom`, and at `stacked` where one provider stands after
    them (`active_rules`), their rules' elsewhere. `Paired` registers it with
    its detached form (`RuleHandler`); `Bare` registers it alone; `Replaced`,
    a `Paired`, replaces its live handler alone; `Overriding` overrides the
    base provider's `_rule_at` with it, inheriting the base intercept map."""
    from qwix._src.providers import qt  # pylint: disable=g-import-not-at-top

    custom = qconfig.QuantizationRule(
        module_path='custom', weight_qtype=jnp.int4
    )

    def answer(module_path, after, fallthrough):
      if tuple(module_path) == ('custom',) or (
          tuple(module_path) == ('stacked',) and after == 1
      ):
        return custom
      return fallthrough()

    # pylint: disable=protected-access
    class Bare(qt.QtProvider):

      def live(self, op_name, module_path):
        return answer(
            module_path,
            len(qconfig.active_rules()),
            lambda: self._rule_at(op_name, module_path),
        )

      def handler(self):
        return self.live

      def get_intercept_map(self):
        return {
            **super().get_intercept_map(),
            'qwix._src.qconfig.get_rule_at': self.handler(),
        }

    class Paired(Bare):

      def detached(self, op_name, module_path, rest):
        return answer(
            module_path,
            len(rest.handlers),
            lambda: self._detached_rule_at(op_name, module_path, rest),
        )

      def handler(self):
        return qconfig.RuleHandler(self.live, self.detached)

    class Replaced(Paired):

      def get_intercept_map(self):
        return {
            **super().get_intercept_map(),
            'qwix._src.qconfig.get_rule_at': self.live,
        }

    class Overriding(qt.QtProvider):

      def _rule_at(self, op_name, module_path):
        return answer(
            module_path,
            len(qconfig.active_rules()),
            lambda: super(Overriding, self)._rule_at(op_name, module_path),
        )

    return Paired, Bare, Replaced, Overriding

  def test_captured_rules_answer_as_rule_at_did_after_interception_ends(self):
    """`captured_rules` holds the active `get_rule_at` handlers in dispatch
    order: its `rule_at` answers at every path as `get_rule_at` did where it
    was taken, after their interception ends, through each one's detached
    form: an outer provider's own handler's (a custom one's, at a path the
    nested stock provider misses, and at one where it reads the providers
    after it), the nested provider's rule where the outer one matches none,
    counting no rule match; with none active, none."""
    paired, *_ = self._custom_kinds()
    other = qconfig.QuantizationRule(module_path='other', weight_qtype=jnp.int4)
    provider = paired([other])
    paths, (captured, answered) = self._nested_under(provider)
    self.assertLen(captured.handlers, 2)
    self.assertEqual(
        [captured.rule_at('dot_general', path) for path in paths], answered
    )
    self.assertEqual(
        [None if rule is None else rule.module_path for rule in answered],
        ['child', 'other', 'custom', 'custom', None],
    )
    self.assertIsNone(captured.rule_at('einsum', ('nowhere',)))
    self.assertEqual(
        [r.module_path for r in provider.get_unused_rules()], ['other']
    )
    self.assertIsNone(
        qconfig.captured_rules().rule_at('dot_general', ('other',))
    )

  def test_captured_rules_refuse_a_handler_with_no_detached_form(self):
    """A `get_rule_at` handler registered alone, a provider's own, one a
    subclass puts in place of its parent's paired one, or a subclass's own
    `_rule_at` under the base intercept map, is refused a capture, which would
    answer otherwise than it does where it reads more than the providers'
    rules; live, each answers as its handler does."""
    _, *alone = self._custom_kinds()
    for kind in alone:
      _, (captured, answered) = self._nested_under(kind([]))
      self.assertIsInstance(captured, ValueError)
      self.assertEqual(answered[2].module_path, 'custom')

  def test_a_module_roots_identity_tells_a_model_applied_afresh_apart(self):
    """`current_module_root` is one identity for a model and its submodules,
    another for a model applied afresh within one's call, though both count
    their paths from () alike; the quantized nnx model whose call is innermost,
    a clone or a graph merged again called within the original's its own; None
    outside every module."""
    from flax import linen as nn  # pylint: disable=g-import-not-at-top

    seen = {}

    class Child(nn.Module):

      @nn.compact
      def __call__(self, x):
        seen['fresh'] = (qconfig.current_module_path(),
                         qconfig.current_module_root())
        return x

    class Inner(nn.Module):

      @nn.compact
      def __call__(self, x):
        seen['inner'] = (qconfig.current_module_path(),
                         qconfig.current_module_root())
        return Child().apply({}, x)

    class Outer(nn.Module):

      @nn.compact
      def __call__(self, x):
        seen['outer'] = (qconfig.current_module_path(),
                         qconfig.current_module_root())
        return Inner(name='inner')(x)

    Outer().apply({}, jnp.ones((1, 4)))
    (outer_path, outer), (inner_path, inner), (fresh_path, fresh) = (
        seen['outer'], seen['inner'], seen['fresh'])
    self.assertEqual((outer_path, inner_path, fresh_path),
                     ((), ('inner',), ()))
    self.assertIs(outer, inner)
    self.assertIsNot(fresh, outer)
    self.assertIsNone(qconfig.current_module_root())

    seen.clear()
    nested = []

    class Tracked(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.lin = nnx.Linear(4, 4, rngs=rngs)

      def __call__(self, x):
        seen[id(self)] = qconfig.current_module_root()
        y = self.lin(x)
        return nested.pop()(y) if nested else y

    rule = qconfig.QuantizationRule(module_path='.*', weight_qtype=jnp.int8)
    quantized = qwix_model.quantize_model(
        Tracked(nnx.Rngs(0)), ptq.PtqProvider([rule]), jnp.ones((1, 4)))
    cloned = nnx.clone(quantized)
    merged = nnx.merge(*nnx.split(quantized))
    # A clone and a graph merged again, each called within the original's call.
    seen.clear()
    nested.extend([merged, cloned])
    quantized(jnp.ones((1, 4)))
    for each in (quantized, cloned, merged):
      self.assertIs(seen[id(each)], each)
    self.assertIsNone(qconfig.current_module_root())

  def test_active_rules_state_each_providers_rules_in_fallthrough_order(self):
    """`active_rules` gives each active provider's rules, in the order a query
    falls through them: the first rule among them matching a module is the one
    `get_current_rule` takes there; () where none intercepts."""
    import re  # pylint: disable=g-import-not-at-top
    from flax import linen as nn  # pylint: disable=g-import-not-at-top
    from qwix._src.providers import qt  # pylint: disable=g-import-not-at-top

    seen = []

    class Child(nn.Module):

      @nn.compact
      def __call__(self, x):
        path = '/'.join(qconfig.current_module_path())
        stack = qconfig.active_rules()
        first = next(
            rule
            for _, rules, _ in stack
            for rule in rules
            if re.fullmatch(rule.module_path, path)
        )
        seen.append((stack, first, qconfig.get_current_rule('dot_general')))
        return x

    inner = qconfig.QuantizationRule(
        module_path='.*', weight_qtype=jnp.int8, act_qtype=jnp.int8
    )
    child = qwix_model.quantize_model(Child(), qt.QtProvider([inner]))

    class Parent(nn.Module):
      child: nn.Module

      @nn.compact
      def __call__(self, x):
        return self.child(x)

    outer = qconfig.QuantizationRule(module_path='child', weight_qtype=jnp.int4)
    parent = qwix_model.quantize_model(Parent(child), qt.QtProvider([outer]))
    parent.init(jax.random.key(0), jnp.ones((1, 4)))
    self.assertNotEmpty(seen)
    stack, first, taken = seen[-1]
    self.assertEqual(
        sorted(tuple(r.module_path for r in rules) for _, rules, _ in stack),
        [('.*',), ('child',)],
    )
    kind = f'{qt.QtProvider.__module__}.{qt.QtProvider.__qualname__}'
    self.assertEqual([k for k, _, _ in stack], [kind, kind])
    self.assertIs(first, taken)
    self.assertEqual(qconfig.active_rules(), ())

  def test_dispatch_key_states_a_providers_own_options(self):
    """Providers of one kind and rules, the options their ops read apart,
    state apart; alike, alike."""
    from qwix._src.providers import odml  # pylint: disable=g-import-not-at-top

    rule = qconfig.QuantizationRule(module_path='.*', weight_qtype=jnp.int8)
    plain = odml.OdmlQatProvider([rule])
    ranged = odml.OdmlQatProvider([rule], fixed_range_for_inputs=(0.0, 1.0))
    self.assertEqual(
        plain.dispatch_key(), odml.OdmlQatProvider([rule]).dispatch_key()
    )
    self.assertNotEqual(plain.dispatch_key(), ranged.dispatch_key())
    # Injected routines, or a subclass not opting in, state none.
    injected = ptq.PtqProvider([rule], _einsum_fn=lambda *a, **k: None)
    self.assertIsNone(injected.dispatch_key())
    self.assertIsNotNone(ptq.PtqProvider([rule]).dispatch_key())

    class Own(ptq.PtqProvider):
      pass

    self.assertIsNone(Own([rule]).dispatch_key())

  def test_all_rules_used(self):
    rules = [
        qconfig.QuantizationRule(
            weight_qtype="float8_e4m3fn",
            act_qtype="float8_e4m3fn",
            act_static_scale=False,
        ),
    ]
    provider = ptq.PtqProvider(rules)
    quant_model = qwix_model.quantize_model(self.model, provider, self.x)

    # Check unused rules.
    self.assertEmpty(provider.get_unused_rules())

    # Check that all layers are quantized.
    self.assertIsInstance(quant_model.lin1.kernel.array, qarray.QArray)
    self.assertIsInstance(quant_model.lin2.kernel.array, qarray.QArray)
    self.assertIsInstance(quant_model.layers[0].kernel.array, qarray.QArray)
    self.assertIsInstance(quant_model.layers[1].kernel.array, qarray.QArray)

  def test_some_rules_unused(self):
    rules = [
        qconfig.QuantizationRule(
            module_path=r"layers/\d+",
            weight_qtype="float8_e4m3fn",
            act_qtype="float8_e4m3fn",
            act_static_scale=False,
        ),
        qconfig.QuantizationRule(
            module_path=r"LIN\d+",  # Typo in module path.
            weight_qtype="float8_e4m3fn",
            act_qtype="float8_e4m3fn",
            act_static_scale=False,
        ),
    ]
    provider = ptq.PtqProvider(rules)
    quant_model = qwix_model.quantize_model(self.model, provider, self.x)
    unused_rules = provider.get_unused_rules()

    # Check unused rules.
    self.assertLen(unused_rules, 1)
    self.assertEqual(unused_rules[0].module_path, rules[1].module_path)

    # Check that lin1 and lin2 are not quantized.
    self.assertFalse(hasattr(quant_model.lin1.kernel, "array"))
    self.assertFalse(hasattr(quant_model.lin2.kernel, "array"))

    # Check that layers are quantized.
    self.assertIsInstance(quant_model.layers[0].kernel.array, qarray.QArray)
    self.assertIsInstance(quant_model.layers[1].kernel.array, qarray.QArray)

  def test_get_unused_rules_before_quantize_model(self):
    rules = [
        qconfig.QuantizationRule(
            module_path=r"layers/\d+",
            weight_qtype="float8_e4m3fn",
            act_qtype="float8_e4m3fn",
            act_static_scale=False,
        ),
    ]
    provider = ptq.PtqProvider(rules)
    with self.assertRaisesRegex(
        ValueError,
        "Quantization is not completed yet. Please call `quantize_model`"
        " before calling `get_unused_rules`.",
    ):
      provider.get_unused_rules()

    qwix_model.quantize_model(self.model, provider, self.x)
    self.assertEmpty(provider.get_unused_rules())

  def test_invalid_rule_static_scale_without_act_qtype(self):
    with self.assertRaisesRegex(
        ValueError,
        "act_static_scale is set to True but act_qtype is None",
    ):
      ptq.PtqProvider([
          qconfig.QuantizationRule(
              weight_qtype="int8",
              act_static_scale=True,
          )
      ])


if __name__ == "__main__":
  absltest.main()
