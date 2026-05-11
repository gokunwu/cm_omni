"""Stage-2 omni-modal pretraining entrypoint."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist

from cm_omni.modeling.configuration_cm_omni import load_cm_omni_config
from cm_omni.modeling.omni_model import CMOmniModel
from cm_omni.training.checkpointing import (
    AsyncCheckpointWriter,
    build_checkpoint_payload,
    load_checkpoint,
    resolve_resume_checkpoint,
    save_checkpoint,
)
from cm_omni.training.data_pipeline import (
    StageBatchConfig,
    build_stage_dataloader,
    iter_infinite_batches,
    resolve_stage_data_paths,
)
from cm_omni.training.deepspeed_utils import initialize_deepspeed
from cm_omni.training.evaluation_utils import evaluate_stage2
from cm_omni.training.fsdp_utils import (
    cleanup_distributed,
    is_linux_gpu_env,
    is_main_process,
    maybe_wrap_fsdp,
    setup_distributed,
    state_dict_for_checkpoint,
)
from cm_omni.training.loss_monitor import LossMonitor
from cm_omni.training.metrics_logging import (
    BestMetricTracker,
    append_metrics_record,
    get_metric_value,
    utc_now_iso,
    write_metrics_summary,
)
from cm_omni.training.runtime_utils import (
    build_autocast_context,
    build_adamw_optimizer,
    build_grad_scaler,
    build_optimizer_param_groups,
    build_warmup_decay_scheduler,
    estimate_grad_norm,
    StepProfiler,
    validate_optimizer_param_groups,
)
from cm_omni.training.stage_config import load_stage_config


def enforce_offline_mode() -> None:
    """Disable remote model downloads by default."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("CM_OMNI_ALLOW_MODEL_DOWNLOAD", "0")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage-2 omni pretraining for CM-Omni")
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--text-len", type=int, default=None)
    parser.add_argument("--image-len", type=int, default=None)
    parser.add_argument("--audio-len", type=int, default=None)
    parser.add_argument("--video-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--save-dir", type=str, default="checkpoints/stage2")
    parser.add_argument("--use-fsdp", action="store_true")
    parser.add_argument("--use-deepspeed", action="store_true")
    parser.add_argument("--deepspeed-config", type=str, default="configs/deepspeed_zero3_bf16.json")
    parser.add_argument("--data-paths", nargs="*", default=None)
    parser.add_argument("--tokenizer-path", type=str, default="")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--precision", type=str, default=None)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--attention-backend", choices=["auto", "flash", "mem_efficient", "math"], default=None)
    parser.add_argument("--no-decay-for-bias-and-norm", action="store_true")
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--resume-map-location", type=str, default="cpu")
    parser.add_argument("--no-resume-rng", action="store_true")
    parser.add_argument("--resume-nonstrict", action="store_true")
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-max-batches", type=int, default=10)
    parser.add_argument("--eval-data-paths", nargs="*", default=None)
    parser.add_argument("--metrics-file", type=str, default="")
    parser.add_argument("--best-metric", type=str, default="total_loss")
    parser.add_argument("--best-mode", choices=["min", "max"], default="min")
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--summary-json-path", type=str, default="")
    parser.add_argument("--summary-md-path", type=str, default="")
    parser.add_argument("--no-write-summary", action="store_true")
    parser.add_argument("--no-save-best", action="store_true")
    parser.add_argument("--lr-schedule-unit", choices=["steps", "tokens"], default="steps")
    parser.add_argument("--target-tokens", type=int, default=0)
    parser.add_argument("--warmup-tokens", type=int, default=0)
    parser.add_argument("--target-tokens-per-step", type=int, default=0)
    parser.add_argument("--profile-steps", action="store_true")
    parser.add_argument("--async-checkpoint", action="store_true")
    parser.add_argument("--log-grad-stats", action="store_true")
    return parser.parse_args()


def main() -> None:
    enforce_offline_mode()
    args = parse_args()
    stage_cfg = load_stage_config(args.config, default_stage="omni_pretrain")

    seed = args.seed if args.seed is not None else stage_cfg.seed
    torch.manual_seed(seed)
    ctx = setup_distributed()

    device = torch.device("cuda", ctx.local_rank) if is_linux_gpu_env() else torch.device("cpu")

    use_fsdp = bool(args.use_fsdp or stage_cfg.parallel.fsdp)
    use_deepspeed = bool(args.use_deepspeed or stage_cfg.parallel.deepspeed_zero3)
    pin_memory = bool(args.pin_memory or stage_cfg.runtime.pin_memory)
    persistent_workers = bool(args.persistent_workers or stage_cfg.runtime.persistent_workers)
    prefetch_factor = max(1, args.prefetch_factor if args.prefetch_factor > 0 else stage_cfg.runtime.prefetch_factor)
    profile_steps = bool(profile_steps or stage_cfg.runtime.profile_steps)
    log_grad_stats = bool(log_grad_stats or stage_cfg.runtime.log_grad_stats)
    fused_adamw = bool(stage_cfg.runtime.fused_adamw)
    save_model_only_every = max(0, int(stage_cfg.runtime.save_model_only_every))
    if use_fsdp and use_deepspeed:
        raise RuntimeError("Choose exactly one distributed backend: FSDP or DeepSpeed (not both).")

    cfg = load_cm_omni_config(args.config)
    if args.gradient_checkpointing:
        cfg.gradient_checkpointing = True
    if args.attention_backend:
        cfg.attention_backend = args.attention_backend
    model = CMOmniModel(cfg).to(device)
    model = maybe_wrap_fsdp(model, enable_fsdp=use_fsdp)

    lr = args.lr if args.lr is not None else stage_cfg.optimization.lr
    steps = args.steps if args.steps is not None else stage_cfg.schedule.total_steps
    batch_size = (
        args.batch_size if args.batch_size is not None else max(1, stage_cfg.data.get_int("micro_batch_size", 2))
    )
    text_len = (
        args.text_len
        if args.text_len is not None
        else max(1, stage_cfg.data.get_int("seq_len_text", stage_cfg.data.get_int("seq_len", 64)))
    )
    image_len = (
        args.image_len
        if args.image_len is not None
        else max(1, stage_cfg.data.get_int("image_len", 16))
    )
    audio_len = (
        args.audio_len
        if args.audio_len is not None
        else max(1, stage_cfg.data.get_int("seq_len_audio", stage_cfg.data.get_int("audio_len", 64)))
    )
    video_len = (
        args.video_len
        if args.video_len is not None
        else max(1, stage_cfg.data.get_int("seq_len_video", stage_cfg.data.get_int("video_len", 24)))
    )
    log_every = args.log_every if args.log_every is not None else stage_cfg.schedule.log_every
    save_every = args.save_every if args.save_every is not None else stage_cfg.schedule.save_every
    precision = args.precision if args.precision is not None else stage_cfg.runtime.precision
    grad_accum_steps = (
        max(1, args.grad_accum_steps)
        if args.grad_accum_steps is not None
        else max(1, stage_cfg.optimization.grad_accum_steps)
    )
    eval_every = args.eval_every if args.eval_every is not None else stage_cfg.schedule.eval_every
    eval_max_batches = max(1, args.eval_max_batches)
    schedule_unit = args.lr_schedule_unit.strip().lower()
    est_tokens_per_step = max(1, batch_size * text_len * max(1, grad_accum_steps) * max(1, ctx.world_size))
    total_tokens = args.target_tokens if args.target_tokens > 0 else steps * est_tokens_per_step
    warmup_tokens = args.warmup_tokens if args.warmup_tokens > 0 else stage_cfg.schedule.warmup_steps * est_tokens_per_step
    metrics_path = Path(args.metrics_file) if args.metrics_file else Path(args.save_dir) / "metrics.jsonl"
    best_tracker = BestMetricTracker(metric_name=args.best_metric, mode=args.best_mode)
    early_stop_patience = max(0, int(args.early_stop_patience))
    early_stop_min_delta = max(0.0, float(args.early_stop_min_delta))
    no_improve_evals = 0
    early_stopped = False

    param_groups = build_optimizer_param_groups(
        model,
        weight_decay=stage_cfg.optimization.weight_decay,
        no_decay_for_bias_and_norm=bool(args.no_decay_for_bias_and_norm),
    )
    validate_optimizer_param_groups(model, param_groups)
    optimizer = build_adamw_optimizer(param_groups, lr=lr, betas=stage_cfg.optimization.betas, fused=fused_adamw)

    engine = None
    if use_deepspeed:
        engine, optimizer = initialize_deepspeed(
            model=model,
            optimizer=optimizer,
            model_parameters=model.parameters(),
            config_path=args.deepspeed_config or stage_cfg.parallel.deepspeed_config,
            strict=bool(stage_cfg.runtime.production_mode),
            zero_overrides={
                "overlap_comm": bool(stage_cfg.parallel.deepspeed_overlap_comm),
                "reduce_scatter": bool(stage_cfg.parallel.deepspeed_reduce_scatter),
                "contiguous_gradients": bool(stage_cfg.parallel.deepspeed_contiguous_gradients),
            },
        )
    scheduler = build_warmup_decay_scheduler(
        optimizer=optimizer,
        total_steps=steps,
        warmup_steps=stage_cfg.schedule.warmup_steps,
        min_lr=stage_cfg.optimization.min_lr,
        base_lr=lr,
        schedule_unit=schedule_unit,
        total_tokens=total_tokens,
        warmup_tokens=warmup_tokens,
    )
    scaler = build_grad_scaler(device=device, precision=precision)
    model_for_resume = engine.module if engine is not None else model

    global_step = 0
    resume_path = resolve_resume_checkpoint(args.resume, save_dir=args.save_dir)
    if resume_path is not None:
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        payload = load_checkpoint(
            path=resume_path,
            model=model_for_resume,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            map_location=args.resume_map_location,
            strict=not args.resume_nonstrict,
            restore_rng=not args.no_resume_rng,
        )
        global_step = int(payload.get("step", 0))
        extra = payload.get("extra")
        best_tracker = BestMetricTracker.from_extra(extra, metric_name=args.best_metric, mode=args.best_mode)
        if isinstance(extra, dict):
            try:
                no_improve_evals = max(0, int(extra.get("no_improve_evals", 0)))
            except (TypeError, ValueError):
                no_improve_evals = 0
        if is_main_process(ctx):
            print(f"[stage2] resumed from {resume_path} at step={global_step}")

    dataloader, train_sampler = build_stage_dataloader(
        stage_cfg=stage_cfg,
        model_cfg=cfg,
        stage_name="omni_pretrain",
        batch_cfg=StageBatchConfig(
            batch_size=batch_size,
            text_len=text_len,
            image_len=image_len,
            audio_len=audio_len,
            video_len=video_len,
            num_workers=max(0, args.num_workers),
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        ),
        data_paths=args.data_paths,
        tokenizer_path=args.tokenizer_path or stage_cfg.runtime.tokenizer_path,
    )
    if dataloader is None:
        raise RuntimeError(
            "No Stage-2 training data resolved. Provide --data-paths or set CM_OMNI_MINIMAL_DATA_FALLBACK=1."
        )
    batch_iter = iter_infinite_batches(dataloader, sampler=train_sampler, start_epoch=global_step)

    eval_loader = None
    if eval_every > 0:
        eval_paths = (
            args.eval_data_paths
            if args.eval_data_paths
            else resolve_stage_data_paths(stage_cfg, stage_name="omni_pretrain", split="eval")
        )
        eval_loader, _ = build_stage_dataloader(
            stage_cfg=stage_cfg,
            model_cfg=cfg,
            stage_name="omni_pretrain",
            batch_cfg=StageBatchConfig(
                batch_size=batch_size,
                text_len=text_len,
                image_len=image_len,
                audio_len=audio_len,
                video_len=video_len,
                num_workers=max(0, args.num_workers),
                pin_memory=pin_memory,
                persistent_workers=persistent_workers,
                prefetch_factor=prefetch_factor,
            ),
            data_paths=eval_paths,
            tokenizer_path=args.tokenizer_path or stage_cfg.runtime.tokenizer_path,
            split="eval",
            shuffle=False,
        )
        if eval_loader is None and is_main_process(ctx):
            print("[stage2] eval skipped: no eval dataset resolved")

    monitor = LossMonitor(window_size=20)
    ckpt_writer = AsyncCheckpointWriter(enabled=bool(args.async_checkpoint and is_main_process(ctx)))
    profiler = StepProfiler()

    try:
        while global_step < steps:
            if profile_steps:
                profiler.start_step()
            if engine is None:
                optimizer.zero_grad(set_to_none=True)
            if profile_steps:
                profiler.mark("data")

            total_loss_acc = 0.0
            text_loss_acc = 0.0
            speech_loss_acc = 0.0
            tokens_this_step = 0
            micro_steps = 0

            while True:
                batch = next(batch_iter)
                text_input_ids = batch["text_input_ids"]
                assert text_input_ids is not None
                text_input_ids = text_input_ids.to(device)
                text_labels = batch.get("text_labels")
                text_labels = text_labels.to(device) if text_labels is not None else text_input_ids
                tokens_this_step += int((text_labels != -100).sum().item())
                micro_steps += 1
                image_inputs = batch.get("image_inputs")
                audio_inputs = batch.get("audio_inputs")
                video_inputs = batch.get("video_inputs")
                speech_labels = batch.get("speech_labels")
                image_inputs = image_inputs.to(device) if image_inputs is not None else None
                audio_inputs = audio_inputs.to(device) if audio_inputs is not None else None
                video_inputs = video_inputs.to(device) if video_inputs is not None else None
                speech_labels = speech_labels.to(device) if speech_labels is not None else None

                if profile_steps:
                    profiler.mark("forward_backward")
                with build_autocast_context(device=device, precision=precision):
                    if engine is not None:
                        output = engine(
                            text_input_ids=text_input_ids,
                            image_inputs=image_inputs,
                            audio_inputs=audio_inputs,
                            video_inputs=video_inputs,
                            text_labels=text_labels,
                            speech_labels=speech_labels,
                        )
                        text_loss = getattr(output, "text_loss", None)
                        speech_loss = getattr(output, "speech_loss", None)
                    else:
                        output = model(
                            text_input_ids=text_input_ids,
                            image_inputs=image_inputs,
                            audio_inputs=audio_inputs,
                            video_inputs=video_inputs,
                            text_labels=text_labels,
                            speech_labels=speech_labels,
                        )
                        text_loss = output.text_loss
                        speech_loss = output.speech_loss

                    weighted = None
                    if text_loss is not None:
                        weighted = stage_cfg.loss_weights.text_loss * text_loss
                    if speech_loss is not None:
                        speech_term = stage_cfg.loss_weights.speech_loss * speech_loss
                        weighted = speech_term if weighted is None else weighted + speech_term
                    loss = weighted if weighted is not None else output.loss
                assert loss is not None

                total_loss_acc += float(loss.detach().cpu())
                text_loss_acc += output.loss_dict.get("text_loss", 0.0)
                speech_loss_acc += output.loss_dict.get("speech_loss", 0.0)

                accum_divisor = grad_accum_steps if args.target_tokens_per_step <= 0 else 1
                loss_for_backward = loss / max(1, accum_divisor)
                if engine is not None:
                    engine.backward(loss_for_backward)
                else:
                    if scaler.is_enabled():
                        scaler.scale(loss_for_backward).backward()
                    else:
                        loss_for_backward.backward()
                if profile_steps:
                    profiler.mark("data")
                if args.target_tokens_per_step > 0:
                    if tokens_this_step >= args.target_tokens_per_step:
                        break
                    continue
                if micro_steps >= grad_accum_steps:
                    break

            if profile_steps:
                profiler.mark("optimizer")
            if engine is not None:
                engine.step()
                grad_norm_value = float(engine.get_global_grad_norm()) if log_grad_stats and hasattr(engine, "get_global_grad_norm") else 0.0
                overflow = False
                loss_scale = 0.0
            else:
                prev_scale = float(scaler.get_scale()) if scaler.is_enabled() else 0.0
                grad_norm_value = 0.0
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    if log_grad_stats:
                        grad_norm_value = estimate_grad_norm([p for p in model.parameters() if p.requires_grad])
                    if stage_cfg.optimization.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), stage_cfg.optimization.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    loss_scale = float(scaler.get_scale())
                    overflow = bool(loss_scale < prev_scale)
                else:
                    if log_grad_stats:
                        grad_norm_value = estimate_grad_norm([p for p in model.parameters() if p.requires_grad])
                    if stage_cfg.optimization.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), stage_cfg.optimization.grad_clip)
                    optimizer.step()
                    loss_scale = 0.0
                    overflow = False

            if scheduler is not None:
                if schedule_unit == "tokens" and hasattr(scheduler, "step_tokens"):
                    scheduler.step_tokens(tokens_this_step)
                else:
                    scheduler.step()
            if profile_steps:
                profiler.mark("post")

            global_step += 1
            monitor.update(
                total_loss=total_loss_acc / max(micro_steps, 1),
                text_loss=text_loss_acc / max(micro_steps, 1),
                speech_loss=speech_loss_acc / max(micro_steps, 1),
            )
            step_timing = profiler.end_step() if profile_steps else {}

            if global_step % log_every == 0 and is_main_process(ctx):
                print(
                    f"[stage2][step {global_step}] "
                    f"{monitor.format_line(['total_loss', 'text_loss', 'speech_loss'])}"
                )
                append_metrics_record(
                    metrics_path,
                    {
                        "time_utc": utc_now_iso(),
                        "stage": "omni_pretrain",
                        "split": "train",
                        "step": global_step,
                        "total_loss": total_loss_acc / max(micro_steps, 1),
                        "text_loss": text_loss_acc / max(micro_steps, 1),
                        "speech_loss": speech_loss_acc / max(micro_steps, 1),
                        "tokens_this_step": tokens_this_step,
                        "micro_steps": micro_steps,
                        "step_time_sec": step_timing.get("total", 0.0) if profile_steps else 0.0,
                        "tokens_per_sec": (tokens_this_step / step_timing["total"]) if profile_steps and step_timing.get("total", 0.0) > 0 else 0.0,
                        "grad_norm": grad_norm_value if log_grad_stats else 0.0,
                        "loss_scale": loss_scale if log_grad_stats else 0.0,
                        "overflow": int(overflow) if log_grad_stats else 0,
                    },
                )
                if profile_steps:
                    tokps = tokens_this_step / max(step_timing.get("total", 1e-9), 1e-9)
                    print(
                        f"[stage2][perf] tok/s={tokps:.0f} total={step_timing.get('total', 0.0):.3f}s "
                        f"data={step_timing.get('data', 0.0):.3f}s fwdbwd={step_timing.get('forward_backward', 0.0):.3f}s "
                        f"opt={step_timing.get('optimizer', 0.0):.3f}s"
                    )

            if save_every > 0 and global_step % save_every == 0:
                ckpt_path = Path(args.save_dir) / f"step_{global_step}.pt"
                model_to_save = engine.module if engine is not None else model
                model_state = state_dict_for_checkpoint(model_to_save)
                include_opt = not (save_model_only_every > 0 and global_step % save_model_only_every == 0)
                if is_main_process(ctx) and args.async_checkpoint:
                    payload = build_checkpoint_payload(
                        model_state_dict=model_state,
                        optimizer=optimizer,
                        step=global_step,
                        scheduler=scheduler,
                        scaler=scaler,
                        extra={
                            "stage": "omni_pretrain",
                            "no_improve_evals": no_improve_evals,
                            **best_tracker.to_extra(),
                        },
                        include_optimizer_state=include_opt,
                        include_scheduler_state=include_opt,
                        include_scaler_state=include_opt,
                    )
                    ckpt_writer.submit(ckpt_path, payload, save_latest=True)
                    stats = ckpt_writer.last_stats()
                    if stats is not None:
                        print(
                            f"[stage2][ckpt-io] path={stats['path']} size_mb={stats['size_bytes']/1_048_576:.1f} "
                            f"sec={stats['elapsed_sec']:.2f} mbps={stats['mbps']:.1f}"
                        )
                else:
                    save_checkpoint(
                        ckpt_path,
                        model_to_save,
                        optimizer,
                        step=global_step,
                        scheduler=scheduler,
                        scaler=scaler,
                        extra={
                            "stage": "omni_pretrain",
                            "no_improve_evals": no_improve_evals,
                            **best_tracker.to_extra(),
                        },
                        should_write=is_main_process(ctx),
                        model_state_dict=model_state,
                        include_optimizer_state=include_opt,
                        include_scheduler_state=include_opt,
                        include_scaler_state=include_opt,
                    )
                if dist.is_available() and dist.is_initialized():
                    dist.barrier()

            if eval_every > 0 and eval_loader is not None and global_step % eval_every == 0:
                eval_model = engine.module if engine is not None else model
                metrics = evaluate_stage2(
                    module=eval_model,
                    dataloader=eval_loader,
                    device=device,
                    precision=precision,
                    max_batches=eval_max_batches,
                    text_weight=stage_cfg.loss_weights.text_loss,
                    speech_weight=stage_cfg.loss_weights.speech_loss,
                )
                eval_metrics = {
                    "total_loss": metrics.total_loss,
                    "text_loss": metrics.text_loss,
                    "speech_loss": metrics.speech_loss,
                    "ppl": metrics.ppl,
                    "batches": metrics.batches,
                }
                best_value = get_metric_value(eval_metrics, args.best_metric)
                improved = False
                if best_value is not None:
                    improved = best_tracker.update(best_value, global_step, min_delta=early_stop_min_delta)
                if improved:
                    no_improve_evals = 0
                else:
                    no_improve_evals += 1
                if is_main_process(ctx):
                    append_metrics_record(
                        metrics_path,
                        {
                            "time_utc": utc_now_iso(),
                            "stage": "omni_pretrain",
                            "split": "eval",
                            "step": global_step,
                            **eval_metrics,
                        },
                    )
                    print(
                        "[stage2][eval]"
                        f"[step {global_step}] total_loss={metrics.total_loss:.4f} "
                        f"text_loss={metrics.text_loss:.4f} speech_loss={metrics.speech_loss:.4f} "
                        f"ppl={metrics.ppl:.4f} batches={metrics.batches}"
                    )
                    if improved and best_value is not None:
                        print(
                            f"[stage2][best] step={global_step} "
                            f"{args.best_metric}={best_value:.6f} mode={args.best_mode}"
                        )
                    if best_value is None:
                        print(f"[stage2][eval] best metric '{args.best_metric}' missing or invalid in eval metrics")

                if early_stop_patience > 0 and no_improve_evals >= early_stop_patience:
                    early_stopped = True
                    if is_main_process(ctx):
                        print(
                            f"[stage2][early-stop] step={global_step} "
                            f"patience={early_stop_patience} no_improve_evals={no_improve_evals}"
                        )
                    break

                if improved and best_value is not None and not args.no_save_best:
                    best_path = Path(args.save_dir) / "best.pt"
                    model_state = state_dict_for_checkpoint(eval_model)
                    if is_main_process(ctx) and args.async_checkpoint:
                        payload = build_checkpoint_payload(
                            model_state_dict=model_state,
                            optimizer=optimizer,
                            step=global_step,
                            scheduler=scheduler,
                            scaler=scaler,
                            extra={
                                "stage": "omni_pretrain",
                                "best_source": "eval",
                                "no_improve_evals": no_improve_evals,
                                **best_tracker.to_extra(),
                            },
                        )
                        ckpt_writer.submit(best_path, payload, save_latest=False)
                        stats = ckpt_writer.last_stats()
                        if stats is not None:
                            print(
                                f"[stage2][ckpt-io] path={stats['path']} size_mb={stats['size_bytes']/1_048_576:.1f} "
                                f"sec={stats['elapsed_sec']:.2f} mbps={stats['mbps']:.1f}"
                            )
                    else:
                        save_checkpoint(
                            best_path,
                            eval_model,
                            optimizer,
                            step=global_step,
                            scheduler=scheduler,
                            scaler=scaler,
                            extra={
                                "stage": "omni_pretrain",
                                "best_source": "eval",
                                "no_improve_evals": no_improve_evals,
                                **best_tracker.to_extra(),
                            },
                            save_latest=False,
                            should_write=is_main_process(ctx),
                            model_state_dict=model_state,
                        )
                    if dist.is_available() and dist.is_initialized():
                        dist.barrier()

        if is_main_process(ctx) and not args.no_write_summary:
            json_summary_path = Path(args.summary_json_path) if args.summary_json_path else metrics_path.with_name(
                "metrics_summary.json"
            )
            md_summary_path = Path(args.summary_md_path) if args.summary_md_path else metrics_path.with_name(
                "metrics_summary.md"
            )
            write_metrics_summary(
                metrics_path=metrics_path,
                stage_name="omni_pretrain",
                best_metric=args.best_metric,
                best_mode=args.best_mode,
                summary_json_path=json_summary_path,
                summary_md_path=md_summary_path,
                extra={
                    "final_step": global_step,
                    "target_steps": steps,
                    "early_stopped": early_stopped,
                    "early_stop_patience": early_stop_patience,
                    "early_stop_min_delta": early_stop_min_delta,
                },
            )
            print(f"[stage2] summary json: {json_summary_path}")
            print(f"[stage2] summary md: {md_summary_path}")
        if is_main_process(ctx):
            print("[stage2] done")
    finally:
        ckpt_writer.close()
        cleanup_distributed()


if __name__ == "__main__":
    main()
