"""Evaluation helpers for stage training scripts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.utils.data import DataLoader

from cm_omni.training.runtime_utils import build_autocast_context


@dataclass
class EvalMetrics:
    total_loss: float
    text_loss: float
    speech_loss: float
    ppl: float
    batches: int


def _distributed_mean(sum_value: float, count: int, device: torch.device) -> tuple[float, int]:
    if not dist.is_available() or not dist.is_initialized():
        return sum_value, count
    tensor = torch.tensor([sum_value, float(count)], device=device, dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor[0].item()), int(tensor[1].item())


def _safe_ppl(text_loss: float) -> float:
    return float(math.exp(min(max(text_loss, 0.0), 20.0)))


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _talker_hidden_from_tokens(text_input_ids: Tensor, d_model: int) -> Tensor:
    positions = torch.arange(d_model, device=text_input_ids.device, dtype=torch.float32)
    freqs = 1.0 + (positions / max(float(d_model), 1.0)) * 32.0
    base = text_input_ids.to(torch.float32).unsqueeze(-1)
    return torch.sin(base / freqs) + torch.cos((base + 1.0) / (freqs + 0.5))


def evaluate_stage1(
    module: nn.Module,
    dataloader: DataLoader[Dict[str, Optional[Tensor]]],
    device: torch.device,
    precision: str,
    max_batches: int,
) -> EvalMetrics:
    was_training = module.training
    module.eval()
    total_losses: list[float] = []
    text_losses: list[float] = []
    seen = 0
    with torch.no_grad():
        for batch in dataloader:
            text_input_ids = batch["text_input_ids"]
            if text_input_ids is None:
                continue
            text_labels = batch.get("text_labels")
            text_input_ids = text_input_ids.to(device)
            text_labels = text_labels.to(device) if text_labels is not None else text_input_ids
            with build_autocast_context(device=device, precision=precision):
                out = module(text_input_ids=text_input_ids, text_labels=text_labels)
                loss = out.text_loss if getattr(out, "text_loss", None) is not None else out.loss
            if loss is None:
                continue
            total_losses.append(float(loss.detach().cpu()))
            text_losses.append(out.loss_dict.get("text_loss", float(loss.detach().cpu())))
            seen += 1
            if seen >= max_batches:
                break
    if was_training:
        module.train()

    total = _mean(total_losses)
    text = _mean(text_losses) if text_losses else total
    total_sum, count = _distributed_mean(total * max(seen, 1), max(seen, 1), device=device)
    text_sum, _ = _distributed_mean(text * max(seen, 1), max(seen, 1), device=device)
    count = max(count, 1)
    total_avg = total_sum / count
    text_avg = text_sum / count
    return EvalMetrics(
        total_loss=total_avg,
        text_loss=text_avg,
        speech_loss=0.0,
        ppl=_safe_ppl(text_avg),
        batches=count,
    )


def evaluate_stage2(
    module: nn.Module,
    dataloader: DataLoader[Dict[str, Optional[Tensor]]],
    device: torch.device,
    precision: str,
    max_batches: int,
    text_weight: float,
    speech_weight: float,
) -> EvalMetrics:
    was_training = module.training
    module.eval()
    total_losses: list[float] = []
    text_losses: list[float] = []
    speech_losses: list[float] = []
    seen = 0
    with torch.no_grad():
        for batch in dataloader:
            text_input_ids = batch["text_input_ids"]
            if text_input_ids is None:
                continue
            text_labels = batch.get("text_labels")
            image_inputs = batch.get("image_inputs")
            audio_inputs = batch.get("audio_inputs")
            video_inputs = batch.get("video_inputs")
            speech_labels = batch.get("speech_labels")
            text_input_ids = text_input_ids.to(device)
            text_labels = text_labels.to(device) if text_labels is not None else text_input_ids
            image_inputs = image_inputs.to(device) if image_inputs is not None else None
            audio_inputs = audio_inputs.to(device) if audio_inputs is not None else None
            video_inputs = video_inputs.to(device) if video_inputs is not None else None
            speech_labels = speech_labels.to(device) if speech_labels is not None else None
            with build_autocast_context(device=device, precision=precision):
                out = module(
                    text_input_ids=text_input_ids,
                    image_inputs=image_inputs,
                    audio_inputs=audio_inputs,
                    video_inputs=video_inputs,
                    text_labels=text_labels,
                    speech_labels=speech_labels,
                )
                weighted = None
                if out.text_loss is not None:
                    weighted = text_weight * out.text_loss
                if out.speech_loss is not None:
                    term = speech_weight * out.speech_loss
                    weighted = term if weighted is None else weighted + term
                loss = weighted if weighted is not None else out.loss
            if loss is None:
                continue
            total_losses.append(float(loss.detach().cpu()))
            text_losses.append(out.loss_dict.get("text_loss", 0.0))
            speech_losses.append(out.loss_dict.get("speech_loss", 0.0))
            seen += 1
            if seen >= max_batches:
                break
    if was_training:
        module.train()

    total = _mean(total_losses)
    text = _mean(text_losses)
    speech = _mean(speech_losses)
    total_sum, count = _distributed_mean(total * max(seen, 1), max(seen, 1), device=device)
    text_sum, _ = _distributed_mean(text * max(seen, 1), max(seen, 1), device=device)
    speech_sum, _ = _distributed_mean(speech * max(seen, 1), max(seen, 1), device=device)
    count = max(count, 1)
    total_avg = total_sum / count
    text_avg = text_sum / count
    speech_avg = speech_sum / count
    return EvalMetrics(
        total_loss=total_avg,
        text_loss=text_avg,
        speech_loss=speech_avg,
        ppl=_safe_ppl(text_avg),
        batches=count,
    )


def evaluate_stage3(
    module: nn.Module,
    dataloader: DataLoader[Dict[str, Optional[Tensor]]],
    device: torch.device,
    precision: str,
    max_batches: int,
    text_weight: float,
    speech_weight: float,
    d_model: int,
    speech_vocab_size: int,
    num_codebooks: int,
) -> EvalMetrics:
    was_training = module.training
    module.eval()
    total_losses: list[float] = []
    text_losses: list[float] = []
    speech_losses: list[float] = []
    seen = 0
    with torch.no_grad():
        for batch in dataloader:
            text_input_ids = batch["text_input_ids"]
            if text_input_ids is None:
                continue
            text_input_ids = text_input_ids.to(device)
            text_labels = batch.get("text_labels")
            text_labels = text_labels.to(device) if text_labels is not None else text_input_ids
            hidden_states = batch.get("hidden_states")
            hidden_states = hidden_states.to(device) if hidden_states is not None else None
            if hidden_states is None:
                hidden_states = _talker_hidden_from_tokens(text_input_ids, d_model=d_model)
            speech_labels = batch.get("speech_labels")
            if speech_labels is None:
                speech_labels = (text_input_ids % speech_vocab_size).unsqueeze(-1).repeat(1, 1, num_codebooks)
            speech_labels = speech_labels.to(device)
            with build_autocast_context(device=device, precision=precision):
                out = module(hidden_states=hidden_states, text_labels=text_labels, speech_labels=speech_labels)
                weighted = None
                if out.text_loss is not None:
                    weighted = text_weight * out.text_loss
                if out.speech_loss is not None:
                    term = speech_weight * out.speech_loss
                    weighted = term if weighted is None else weighted + term
                loss = weighted if weighted is not None else out.loss
            if loss is None:
                continue
            total_losses.append(float(loss.detach().cpu()))
            text_losses.append(float(out.text_loss.detach().cpu()) if out.text_loss is not None else 0.0)
            speech_losses.append(float(out.speech_loss.detach().cpu()) if out.speech_loss is not None else 0.0)
            seen += 1
            if seen >= max_batches:
                break
    if was_training:
        module.train()

    total = _mean(total_losses)
    text = _mean(text_losses)
    speech = _mean(speech_losses)
    total_sum, count = _distributed_mean(total * max(seen, 1), max(seen, 1), device=device)
    text_sum, _ = _distributed_mean(text * max(seen, 1), max(seen, 1), device=device)
    speech_sum, _ = _distributed_mean(speech * max(seen, 1), max(seen, 1), device=device)
    count = max(count, 1)
    total_avg = total_sum / count
    text_avg = text_sum / count
    speech_avg = speech_sum / count
    return EvalMetrics(
        total_loss=total_avg,
        text_loss=text_avg,
        speech_loss=speech_avg,
        ppl=_safe_ppl(text_avg),
        batches=count,
    )
