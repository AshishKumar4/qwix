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
"""Model-level quantization config."""

from collections.abc import Callable, Collection, Sequence
import dataclasses
import re
from typing import Any

from absl import logging
from flax import linen as nn
from flax import nnx
import jax
from jax.experimental import pallas as pl
from qwix._src import aux_data
from qwix._src import interception
from qwix._src.utils import flax_util


@dataclasses.dataclass(frozen=True, kw_only=True)
class QuantizationRule:
  """Quantization rules that match and configure the quantization behavior."""

  ########################################################
  ### "Keys" that are used to match modules.
  ########################################################

  # A regex for matching the module path.
  module_path: str = '.*'

  # The ops this rule applies to, which is a collection of op names, e.g.,
  # einsum. If not set, the rule applies to all ops.
  op_names: Collection[str] = ()

  ########################################################
  ### "Configs" that specify the quantization behavior.
  ########################################################

  # Quantized type for weights.
  weight_qtype: jax.typing.DTypeLike | None = None

  # If set, quantize the activations to the given type.
  act_qtype: jax.typing.DTypeLike | None = None

  # If set, enable subchannel for the innermost (last) contraction axis with the
  # given tile size.
  # If it's a float, it must be "1 / tile_count" and the actual tile size will
  # be round(axis_size * tile_size).
  tile_size: int | float | None = None

  # If set, enable static-range quantization for input activations. Quantization
  # statistics for the input activations are collected and will appear in the
  # Flax collection "quant_stats". This requires act_qtype to be set.
  #
  # If None, the default behavior is to use static-range quantization in ODML
  # and dynamic-range quantization in XLA.
  act_static_scale: bool | None = None

  # The method to calibrate weights, in format of <method>[,<args>]. Supported
  # methods are:
  #   absmax[,<scale>]: symmetric quantization using maximum absolute value. A
  #     scale factor is optional, e.g. "absmax,0.8" clips the range to 0.8x.
  #   minmax[,<scale>]: asymmetric quantization using min and max values. A
  #     scale factor is optional.
  #   rms,<scale>: symmetric quantization using root mean square. A scale factor
  #     is required for this method.
  #   fixed,<min>,<max>: use a fixed range [min, max], e.g. "fixed,-10,10". The
  #     quantization is symmetric if min == -max.
  weight_calibration_method: str = 'absmax'

  # The method to calibrate activations. Supported methods are the same as
  # weight_calibration_method. If None, the default behavior is to use minmax
  # in ODML and absmax in XLA.
  act_calibration_method: str | None = None

  # Batch axes when calculating scales for activations. This only applies when
  # static-range quantization is enabled. Batch axes are treated differently
  # during calibration, i.e., the mean of quant stats is calculated along the
  # batch axes. In dynamic-range quantization, the batch axes will have
  # per-channel scales and this config is ignored.
  act_batch_axes: Collection[int] = (0,)


def get_current_rule(op_name: str) -> QuantizationRule | None:
  """Returns the current quantization rule if intercepted, or None otherwise."""
  del op_name
  return None


def get_rule_at(
    op_name: str, module_path: tuple[str, ...]
) -> QuantizationRule | None:
  """Returns the rule the active providers take for `op_name` at `module_path`.

  Read only: no rule match counted, no op id taken, whichever module is
  current. None where no provider intercepts or none matches.
  """
  del op_name, module_path
  return None


@dataclasses.dataclass(frozen=True, eq=False)
class CapturedRules:
  """The providers that were active at `captured_rules`, in dispatch order.

  `rule_at` answers as `get_rule_at` answered where they were captured, at any
  module path and whenever it is asked, after their interception ends too:
  what a computation traced later (a derivative's rule at transposition, a
  loop's body) reads the rules it was called under from, at the modules it
  runs. Each provider answers through its detached lookup
  (`QuantizationProvider.captured_rule_at`), given the providers after it.
  Read only: no rule match counted, no op id taken.
  """

  providers: tuple['QuantizationProvider', ...] = ()

  def rule_at(
      self, op_name: str, module_path: tuple[str, ...]
  ) -> QuantizationRule | None:
    """The first captured provider's answer for `op_name` at `module_path`."""
    if not self.providers:
      return None
    first, *rest = self.providers
    return first.captured_rule_at(
        op_name, module_path, CapturedRules(tuple(rest))
    )


def captured_rules() -> CapturedRules:
  """Returns the active providers as they stand (`CapturedRules`).

  In dispatch order, none where none intercepts.

  Raises:
    ValueError: where an interceptor answers `get_rule_at` by a handler whose
      provider states no detached lookup answering as it does
      (`QuantizationProvider.captured_rule_at`), or outside the providers.
  """
  providers = _captured_providers()
  handlers = interception.active_handlers('qwix._src.qconfig.get_rule_at')
  if len(handlers) != len(providers):
    raise ValueError(
        f'{len(handlers)} interceptors answer get_rule_at and'
        f' {len(providers)} providers are captured: a capture would answer'
        ' otherwise than they do'
    )
  # pylint: disable=protected-access
  for provider, handler in zip(providers, handlers, strict=True):
    kind = type(provider)
    stock = (
        handler == provider._rule_at
        and kind._rule_at is QuantizationProvider._rule_at
    )
    base = QuantizationProvider.captured_rule_at
    if not stock and kind.captured_rule_at is base:
      raise ValueError(
          f'{kind.__qualname__} answers get_rule_at by a handler of its own'
          ' and states no captured_rule_at answering as it does'
      )
  return CapturedRules(providers)


def _captured_providers() -> tuple['QuantizationProvider', ...]:
  """The active providers, in dispatch order (each one's intercept map)."""
  return ()


def active_rules() -> tuple[Any, ...]:
  """Returns each active provider's dispatch key, each provider in turn.

  `QuantizationProvider.dispatch_key`: its kind and rules, and any options
  of its own its interception reads, or None where it states none; in the
  order a query falls through them (`get_current_rule`, `get_rule_at`), or ()
  where none intercepts: what decides every op a module's products take
  within them, whichever provider objects they are.
  """
  return ()


def current_module_path() -> tuple[str, ...]:
  """Returns the current module's path as providers match rules against it."""
  return tuple(map(str, flax_util.get_current_module_path()))


def current_module_root() -> Any:
  """Returns the root of the current module's tree, or None outside a module.

  An identity alone, compared by itself: two modules share it where their
  paths (`current_module_path`) count from one root. A model applied afresh
  within another's call counts its paths from a root of its own, though both
  may read alike (each root's path is ()).
  """
  return flax_util.get_current_module_root()


def check_unsupported_options(op: str, options: dict[str, Any]) -> None:
  """Raises if `options` sets an option that a quantized op must not ignore.

  A provider op takes the options of the intercepted JAX function that it does
  not implement as `**kwargs`, so that options added by newer JAX versions need
  no change in Qwix. It passes them through to JAX when not quantizing. When
  quantizing, it calls this function and ignores the rest, like `precision`:
  Qwix cannot tell whether the user set an option that it does not know, as
  JAX's own callers also pass computed values, e.g. `jnp.dot` does so for
  `preferred_element_type`.

  Args:
    op: The description of the op for the error message.
    options: The options that the op does not implement.
  """
  if options.get('reduction_order') is not None:
    raise NotImplementedError(f'{op} does not support reduction_order.')


class QuantizationProvider:
  """Interface for model integration.

  A provider can be either explicitly called by model authors, or implicitly
  injected into the model by using interception.py.
  """

  def __init__(
      self, rules: Sequence[QuantizationRule], *, disable_jit: bool = False
  ):
    """Initialize the provider.

    Args:
      rules: The quantization rules in the order of precedence.
      disable_jit: Whether to disable JIT when wrapping methods.
    """
    self._rule_matches = [0] * len(rules)
    self._rules = [self._init_rule(rule) for rule in rules]
    self._logged_ops = set()
    self._initial_run_complete = False
    self.disable_jit = disable_jit

  def _init_rule(self, rule: QuantizationRule) -> QuantizationRule:
    """Validate and set default values for the rule."""
    if rule.act_qtype is None and rule.act_static_scale is not None:
      raise ValueError(
          f'Invalid rule: act_static_scale is set to {rule.act_static_scale} '
          'but act_qtype is None. Please either unset act_static_scale, '
          f'or set act_qtype to enable activation quantization. (Rule: {rule})'
      )
    if rule.act_static_scale is None:
      rule = dataclasses.replace(rule, act_static_scale=False)
    if rule.act_calibration_method is None:
      rule = dataclasses.replace(rule, act_calibration_method='absmax')
    return rule

  def _rule_index(self, op_name: str, module_path: str) -> int | None:
    """The index of its first rule for `op_name` at `module_path`, if any."""
    for idx, rule in enumerate(self._rules):
      if re.fullmatch(rule.module_path, module_path) and (
          not rule.op_names or op_name in rule.op_names
      ):
        return idx
    return None

  def _rule_at(
      self, op_name: str, module_path: tuple[str, ...]
  ) -> QuantizationRule | None:
    """This provider's rule for `op_name` at `module_path`, else the next one's.

    Read only, as `get_rule_at` is: no rule match counted, no op id taken.
    """
    rule = self._own_rule(op_name, module_path)
    return rule if rule is not None else get_rule_at(op_name, module_path)

  def _own_rule(
      self, op_name: str, module_path: tuple[str, ...]
  ) -> QuantizationRule | None:
    """Its first rule for `op_name` at `module_path`, read only."""
    idx = self._rule_index(op_name, '/'.join(map(str, module_path)))
    return None if idx is None else self._rules[idx]

  def captured_rule_at(
      self,
      op_name: str,
      module_path: tuple[str, ...],
      rest: CapturedRules,
  ) -> QuantizationRule | None:
    """Its `get_rule_at` handler's answer, detached from interception.

    Its own rule for `op_name` at `module_path`, else as `rest`, the providers
    after it as they were captured, answers. A provider whose intercept map
    answers `get_rule_at` by a handler of its own overrides this to answer as
    that handler does, reading the providers after it through `rest` alone
    (`rest.providers`, `rest.rule_at`), never a live query, which no capture
    replays: `captured_rules` refuses one that does not.

    Args:
      op_name: The op whose rule is asked.
      module_path: The module path the rule is asked at.
      rest: The providers after this one, captured.

    Returns:
      The rule, or None where none matches.
    """
    rule = self._own_rule(op_name, module_path)
    return rule if rule is not None else rest.rule_at(op_name, module_path)

  def _captured_providers(self) -> tuple['QuantizationProvider', ...]:
    """Itself, then the next active providers (`captured_rules`)."""
    return (self, *_captured_providers())

  def dispatch_key(self) -> Any:
    """What decides the ops this provider's interception gives, stated.

    Its kind (its class's qualified name: what it does with the ops its rules
    match), its rules and the options its ops read beside them
    (`_dispatch_options`), where its own class states them: a class opts in
    by defining `_dispatch_options` itself, never by inheriting it, so a
    subclass whose intercept map is its own states none. None where it states
    none, or its options cannot be (routines injected, arrays held).
    """
    own = type(self).__dict__.get('_dispatch_options')
    options = None if own is None else own(self)
    if options is None:
      return None
    kind = f'{type(self).__module__}.{type(self).__qualname__}'
    return kind, tuple(self._rules), options

  def _dispatch_options(self) -> tuple[Any, ...] | None:
    """The base provider's options its ops read: none (it leaves them)."""
    return ()

  def _active_rules(self) -> tuple[Any, ...]:
    """Its dispatch key, then the next active providers' (`active_rules`)."""
    return (self.dispatch_key(), *active_rules())

  def _current_rule(self, op_name: str) -> QuantizationRule | None:
    """This provider's rule for `op_name` at the current module, else the next active provider's.

    A provider with no matching rule leaves the op to the providers it nests
    in or under, as its intercepted ops do when no rule matches: the inner
    call reaches the next active interceptor, this one disabled while it runs.
    """
    rule = self._get_current_rule_and_op_id(op_name, only_rule=True)[0]
    return rule if rule is not None else get_current_rule(op_name)

  def get_intercept_map(self) -> dict[str, Callable[..., Any]]:
    """Returns the intercept map for interception.wrap_func_intercepted."""
    # Common functions that are intercepted by all quantization providers.
    intercept_map = {
        'qwix._src.qconfig.get_current_rule': self._current_rule,
        'qwix._src.qconfig.get_rule_at': self._rule_at,
        'qwix._src.qconfig.active_rules': self._active_rules,
        'qwix._src.qconfig._captured_providers': self._captured_providers,
    }
    if interception.has_attribute('jax.experimental.pallas.pallas_call'):
      # 1. Disable interceptions during the pallas_call factory setup.
      # 2. Wrap the returned callable so that interceptions remain disabled
      #    during deferred execution.
      intercept_map['jax.experimental.pallas.pallas_call'] = (
          lambda *args, **kwargs: interception.disable_interceptions(
              interception.disable_interceptions(pl.pallas_call)(
                  *args, **kwargs
              )
          )
      )
    return intercept_map

  def get_interceptors(
      self,
  ) -> Sequence[Callable[[], interception.Interceptor]]:
    """Returns a list of interceptor factories.

    The default implementation returns a single interceptor that handles
    all ops. Subclasses can override this method to return multiple
    interceptors if needed (e.g. ODML providers).
    """
    return [
        lambda: interception.Interceptor(
            mapping=self.get_intercept_map(), id=id(self)
        )
    ]

  def process_model_inputs(
      self, model: Any, model_args: Sequence[Any], model_kwargs: dict[str, Any]
  ) -> tuple[Any, Sequence[Any], dict[str, Any]]:
    """Process the model and its inputs before it is called."""
    if isinstance(model, nnx.Module):
      for _, node in model.iter_modules():
        # Clear the op_count which is used in _get_current_rule_and_op_id below.
        aux_data.clear(node)
    return model, model_args, model_kwargs

  def process_model_output(self, method_name: str, model_output: Any) -> Any:
    """Process the model output before it is returned."""
    del method_name
    self._initial_run_complete = True
    return model_output

  def _get_current_rule_and_op_id(
      self,
      op_name: str,
      *,
      only_rule: bool = False,
      repeated_call: bool = False,
  ) -> tuple[QuantizationRule | None, str | None]:
    """Returns the quantization rule and a unique op id for given op.

    This function is intended to be called by subclasses.

    Args:
      op_name: The name of the op.
      only_rule: If True, only return the rule and not the op id.
      repeated_call: If True, use the previous op id. This is useful when this
        function is called multiple times for the same op.

    Returns:
      A tuple of the quantization rule and a unique op id for the given op.
    """
    # Lookup the rule.
    module_path = '/'.join(current_module_path())
    rule_idx = self._rule_index(op_name, module_path)
    rule = self._rules[rule_idx] if rule_idx is not None else None
    if rule_idx is not None:
      self._rule_matches[rule_idx] += 1
    if only_rule:
      return rule, None

    # Always generate op_id regardless of whether a rule is found.
    module = flax_util.get_current_module()
    tracking_key = module.scope if isinstance(module, nn.Module) else module
    count = aux_data.get(tracking_key, op_name + '_count', 0)
    if repeated_call:
      count -= 1
    else:
      aux_data.set(tracking_key, op_name + '_count', count + 1)
    op_id = op_name + str(count)

    if (module_path, op_id) not in self._logged_ops:
      # Avoid logging the same message multiple times.
      self._logged_ops.add((module_path, op_id))
      logging.debug(
          '[QWIX] module=%r op=%s rule=%s', module_path, op_id, rule_idx
      )
    return rule, op_id

  def get_unused_rules(self) -> Sequence[QuantizationRule]:
    """Returns the quantization rules that did not match any operations.

    This should be called after model quantization (e.g., `quantize_model`) to
    verify that all rules were applied as expected. A rule is considered unused
    if its `module_path` regex did not match any module's path, or if its
    `op_names` did not match any intercepted operation within a matching module.

    Returns:
      A sequence of unused quantization rules.
    """
    if not self._initial_run_complete:
      raise ValueError(
          'Quantization is not completed yet. Please call `quantize_model`'
          ' before calling `get_unused_rules`.'
      )
    return [
        self._rules[i]
        for i, rule_matches in enumerate(self._rule_matches)
        if rule_matches == 0
    ]
