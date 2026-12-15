# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Generator, Iterable, Sequence

import torch

if TYPE_CHECKING:
    from .attention import ModelKVCache
    from .sequence_modeling import _BCEpisodeContext, _BCSequenceResult, _BCTurn


def _accumulate_parameter_gradients_(
    gradient_sums: dict[str, torch.Tensor],
    *,
    parameter_names: Iterable[str],
    gradients: Iterable[torch.Tensor | None],
) -> None:
    """Add aligned gradients into the caller-owned sequence accumulator in place.

    gradient_sums owns independent, detached storage: clone each first contribution,
    then add subsequent contributions without modifying their tensors. Legitimately
    unused inputs may have None gradients. No other caller-owned state is mutated.
    """
    for name, gradient in zip(parameter_names, gradients, strict=True):
        if gradient is not None:
            if name in gradient_sums:
                gradient_sums[name].add_(gradient.detach())
            else:
                gradient_sums[name] = gradient.detach().clone()


class _BCBlockBackward:
    """Accumulate block gradients until the shared prompt and vision graphs can be differentiated."""

    def __init__(
        self,
        episode_context: _BCEpisodeContext,
        fast_weights: dict[str, torch.Tensor],
        sequence_parameter_gradient_sums: dict[str, torch.Tensor],
    ) -> None:
        self.sequence_parameter_gradient_sums = sequence_parameter_gradient_sums
        self.parameter_groups = episode_context.parameter_groups
        self.visual_outputs = episode_context.visual_outputs
        self.fast_names = set(fast_weights)
        self.prompt_kv = episode_context.prompt_cache.prompt_key_values()
        self.prompt_kv_gradient_sums = tuple(torch.zeros_like(tensor) for tensor in self.prompt_kv)
        self.visual_gradient_sum = (
            torch.zeros_like(self.visual_outputs)
            if self.visual_outputs is not None and self.parameter_groups.vision_parameters else None
        )

    def _accumulate_language_parameter_gradients(self, gradients: Sequence[torch.Tensor | None]) -> None:
        _accumulate_parameter_gradients_(
            self.sequence_parameter_gradient_sums,
            parameter_names=self.parameter_groups.language_parameters,
            gradients=gradients,
        )

    def _accumulate_vision_output_gradients(
        self, turns: list[_BCTurn], gradients: Sequence[torch.Tensor | None],
    ) -> None:
        for turn, gradient in zip(turns, gradients, strict=True):
            if gradient is not None:
                self.visual_gradient_sum[turn.visual_span].add_(gradient.detach())

    def _accumulate_sink_gradients(self, gradients: Sequence[torch.Tensor | None]) -> None:
        for total, gradient in zip(self.prompt_kv_gradient_sums, gradients, strict=True):
            if gradient is not None:
                total.add_(gradient.detach())

    def _backprop_vision_encoder_gradients(self) -> None:
        parameters = self.parameter_groups.vision_parameters
        if self.visual_outputs is None or not parameters:
            return
        assert self.visual_gradient_sum is not None
        gradients = torch.autograd.grad(
            self.visual_outputs, tuple(parameters.values()),
            grad_outputs=self.visual_gradient_sum, allow_unused=True,
        )
        # Preserve an explicit zero gradient for every unused trainable vision parameter.
        _accumulate_parameter_gradients_(
            self.sequence_parameter_gradient_sums, parameter_names=parameters,
            gradients=(
                torch.zeros_like(parameter) if gradient is None else gradient
                for parameter, gradient in zip(parameters.values(), gradients, strict=True)
            ),
        )

    def accumulate_block_gradients(
        self,
        block_loss_sum: torch.Tensor,
        block_turns: list[_BCTurn],
        history: ModelKVCache,
    ) -> None:
        language_parameters = self.parameter_groups.language_parameters
        trainable_visual_turns = [
            turn for turn in block_turns if turn.visual_features is not None and turn.visual_features.requires_grad
        ]
        # Differentiate the block once, then unpack gradients in the same order as the inputs.
        gradients = torch.autograd.grad(
            block_loss_sum,
            (
                *language_parameters.values(),
                *(turn.visual_features for turn in trainable_visual_turns),
                *history.prompt_key_values(),
            ),
            allow_unused=True, create_graph=False,
        )
        language_end = len(language_parameters)
        vision_end = language_end + len(trainable_visual_turns)
        language_gradients = gradients[:language_end]
        vision_output_gradients = gradients[language_end:vision_end]
        sink_gradients = gradients[vision_end:]
        assert all(
            gradient is not None
            for name, gradient in zip(language_parameters, language_gradients)
            if name in self.fast_names
        ), "every fast weight must participate in the outer block loss"

        self._accumulate_language_parameter_gradients(language_gradients)
        self._accumulate_vision_output_gradients(trainable_visual_turns, vision_output_gradients)
        self._accumulate_sink_gradients(sink_gradients)

    def accumulate_episode_gradients_(self) -> None:
        """Add prompt and vision gradients to the sequence accumulator in place."""
        self._accumulate_language_parameter_gradients(torch.autograd.grad(
            self.prompt_kv, tuple(self.parameter_groups.language_parameters.values()),
            grad_outputs=self.prompt_kv_gradient_sums, allow_unused=True,
        ))
        self._backprop_vision_encoder_gradients()


@contextmanager
def _freeze_local_parameters(model: torch.nn.Module) -> Generator[None, None, None]:
    """Temporarily freeze functional-call leaves; restore flags even on failure."""
    # These are functional-call leaves, not the persistent optimizer parameters.
    trainable_local_parameters = [p for p in model.parameters() if p.requires_grad]
    try:
        for parameter in trainable_local_parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter in trainable_local_parameters:
            parameter.requires_grad_(True)


class _FirstOrderGradientBridge(torch.autograd.Function):
    """Expose precomputed local gradients to DDP as one uniform outer graph."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        loss_value: torch.Tensor,
        parameter_count: int,
        *parameters_and_gradients: torch.Tensor,
    ) -> torch.Tensor:
        count = int(parameter_count)
        ctx.parameter_count = count
        ctx.save_for_backward(*parameters_and_gradients[count:])
        return loss_value.detach()

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        gradients = tuple(
            grad_output.to(gradient.dtype) * gradient
            for gradient in ctx.saved_tensors
        )
        return (None, None, *gradients, *(None for _ in range(ctx.parameter_count)))


def _attach_first_order_gradients(
    result: _BCSequenceResult,
    trainable_parameters: dict[str, torch.nn.Parameter],
) -> torch.Tensor:
    # Autograd sums the individual gradients for tied names onto their shared parameter.
    gradients = []
    for name, parameter in trainable_parameters.items():
        gradient = result.gradients.get(name)
        if gradient is None:
            gradient = torch.zeros_like(parameter)
        gradients.append(gradient.detach().to(dtype=parameter.dtype))

    return _FirstOrderGradientBridge.apply(
        result.loss.detach(), len(gradients), *trainable_parameters.values(), *gradients,
    )
