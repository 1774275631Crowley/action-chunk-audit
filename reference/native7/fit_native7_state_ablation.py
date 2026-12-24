"""Fixed-budget actual-state versus masked-state experiment, serial in one model.

Only eight training episodes are optimized. Validation is report-only. Current
measured state is an explicit new observation contract, not tactile or phase.
"""
from pathlib import Path
import datetime
import hashlib
import json
import os
import sys
import time
import traceback

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled', HF_HUB_DISABLE_TELEMETRY='1')
W = Path('./workspace/b601_isaac_workflow')
DATA = W / 'posttraining_preparation/native7_20261030_v2'
PREDECESSOR = W / 'posttraining_preparation/native7_action_lora_tinyfit_20261030_141247'
OUT = W / 'posttraining_preparation' / ('native7_native_state_ablation_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
OUT.mkdir(parents=True)
sys.path[:0] = [str(W), './workspace/T-Rex']

def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

report = dict(status='starting', output=str(OUT), predecessor=str(PREDECESSOR),
              optimizer_steps_by_branch={}, source_files_modified=False, task_success_evaluated=False,
              train_episodes=8, validation_episodes=8, no_tactile=True,
              full_dataset_training=False, validation_use='fixed reporting only; no early stopping or model selection')
write(OUT / 'report.json', report)
try:
    from native7_run_guard import require_exclusive_model_run
    report['resource_gate'] = require_exclusive_model_run()
    import numpy as np
    import torch
    from PIL import Image
    from native7_policy_runtime import Native7Policy, BOUNDARY
    from native7_state_adapter import attach_state_adapter
    from prepare_isaac_native7 import Native7Index
    from qwen_vla import split_slow_fast_embeds, extend_position_ids_for_flare

    start = time.perf_counter()
    policy = Native7Policy(PREDECESSOR / 'boundary_adapter.pt')
    model, processor = policy.model, policy.processor
    predecessor = torch.load(PREDECESSOR / 'boundary_adapter.pt', map_location='cpu', weights_only=True)
    source_stat = (policy.source_path.stat().st_size, policy.source_path.stat().st_mtime_ns)
    state_config = attach_state_adapter(model)
    trainable_names = set(predecessor['trainable_names']) | {n for n, p in model.named_parameters() if n.startswith('state_embedder.')}
    for n, p in model.named_parameters():
        p.requires_grad_(n in trainable_names)
    parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert set(parameters) == trainable_names
    initial = {n: p.detach().cpu().clone() for n, p in parameters.items()}
    initial_hash = {n: hashlib.sha256(t.float().numpy().tobytes()).hexdigest() for n, t in initial.items()}
    stats_all = json.loads((DATA / 'statistics_train_only.json').read_text())
    state_stats = stats_all['state']
    sl, sh = [np.asarray(state_stats[k]) for k in ['q01', 'q99']]
    selection = json.loads((PREDECESSOR / 'sample_selection.json').read_text())
    assert len(selection) == 64
    write(OUT / 'sample_selection.json', selection)
    state_values, caches = [], []
    generator = torch.Generator(device='cuda').manual_seed(20261030)
    extras = torch.Generator(device='cuda').manual_seed(20261101)
    indexes = {s: Native7Index(DATA, s) for s in ['train', 'validation']}
    lookups = {s: {r['episode_id']: (i, r) for i, r in enumerate(d.rows)} for s, d in indexes.items()}
    for item in selection:
        data = indexes[item['split']]
        ri, row = lookups[item['split']][item['episode_id']]
        offset = data.ends[ri - 1] if ri else 0
        sample = data[offset + item['frame']]
        assert sample['audit_only']['frame_index'] == item['frame']
        images = [Image.open(sample['images'][v]).convert('RGB') for v in ['global', 'wrist']]
        content = [{'type': 'image'}, {'type': 'text', 'text': sample['instruction']}, {'type': 'image'}]
        text = processor.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True)
        batch = processor(text=text, images=images, return_tensors='pt', padding=False)
        ids, attention, grid = batch.input_ids.cuda(), batch.attention_mask.cuda(), batch.image_grid_thw.cuda()
        with torch.no_grad():
            embedded = model.prepare_inputs_embeds(input_ids=ids, pixel_values=batch.pixel_values.cuda().to(torch.bfloat16), image_grid_thw=grid)
            merge = model.visual.spatial_merge_size
            nt = int(grid[0, 0] * (grid[0, 1] // merge) * (grid[0, 2] // merge))
            slow, fast = split_slow_fast_embeds(embedded, ids, model.image_token_id, nt)
            pos, _ = model.get_rope_index(input_ids=ids, image_grid_thw=grid, attention_mask=attention)
            pos = pos[:, :, :slow.shape[1]]
            slow = torch.cat([slow, model.flare_queries.expand(1, -1, -1)], dim=1)
            pos = extend_position_ids_for_flare(pos, model.n_flare_tokens)
        clean = torch.tensor(sample['action_normalized_affine_no_clip'], device='cuda', dtype=torch.bfloat16)[None]
        raw_state = np.asarray(sample['audit_only']['state_raw'])
        state_values.append(raw_state.tolist())
        caches.append(dict(metadata=item, slow=slow.detach(), fast=fast.detach(), pos=pos, attention=attention,
            clean=clean, raw=sample['action_raw'], state_raw=raw_state,
            state_norm=torch.tensor(2 * (raw_state - sl) / (sh - sl + 1e-8) - 1, device='cuda', dtype=torch.bfloat16)[None].clamp(-1, 1),
            mask=torch.tensor(sample['action_valid_mask'], device='cuda')[None, :, None],
            noises=[torch.randn(clean.shape, generator=generator, device='cuda', dtype=torch.bfloat16)] +
                   [torch.randn(clean.shape, generator=extras, device='cuda', dtype=torch.bfloat16) for _ in range(2)]))
    np.save(OUT / 'selected_current_measured_states.npy', np.asarray(state_values))
    train = [c for c in caches if c['metadata']['split'] == 'train']
    assert len(train) == 32
    report.update(status='cached_current_observations', trainable_parameter_count=sum(p.numel() for p in parameters.values()),
        state_adapter_config=state_config, state_input_fields=['measured_joint1_to_6_raw', 'mean_measured_finger_position_divided_by_.007'],
        current_state_only=True, history_length=1, state_fit_scope=state_stats['fit_scope'], state_normalization_mode='affine_q01q99_clipped',
        state_encoder_pretrained=False, native_trex_state_encoder=True, action_output_dim_unchanged=7,
        paired_plan=dict(branches=['masked_zero', 'actual'], steps_each=512, accumulation=2, lr=.0003,
                        weight_decay=.01, gradient_clip=1., identical_initial_weights=True,
                        initial_state_token='Original ActionEmbedder with identical fresh Xavier weights; inputs actual or zero', repeated_eval_noises=3),
        forbidden_inputs=['phase', 'material', 'wire_geometry', 'future_state', 'future_RGB', 'tactile'])
    write(OUT / 'report.json', report)
    print('CURRENT_RGB_AND_STATES_CACHED', len(caches), flush=True)

    def state_token(c, mode):
        if mode == 'rgb_only':
            return None
        state = c['state_norm'] if mode == 'actual' else torch.zeros_like(c['state_norm'])
        return model.state_embedder(state).unsqueeze(1)

    def velocity(c, noise, tau, mode):
        parts = [c['slow'], c['fast']]
        token = state_token(c, mode)
        if token is not None:
            parts.append(token)
        parts += [model.t_embedder(tau.expand(1)).unsqueeze(1), model.x_embedder((1 - tau) * c['clean'] + tau * noise)]
        full = torch.cat(parts, dim=1)
        ln = c['slow'].shape[1]
        output = model.model(inputs_embeds=full, position_ids=c['pos'], attention_mask=c['attention'], use_cache=False,
            latent_indexes=torch.arange(ln, device='cuda'), action_indexes=torch.arange(ln, full.shape[1], device='cuda'),
            tactile_indexes=torch.arange(0, 0, device='cuda'))
        return model.final_layer(output.last_hidden_state[:, -16:])

    def loss_channels(c, noise, tau, mode):
        error = (velocity(c, noise, tau, mode).float() - (noise - c['clean']).float()) ** 2
        return (error * c['mask']).sum((0, 1)) / c['mask'].sum()

    def evaluate(label, mode):
        out = OUT / label
        out.mkdir()
        predictions, flows = [], []
        begin = time.perf_counter()
        with torch.no_grad():
            for index, c in enumerate(caches):
                flow = loss_channels(c, c['noises'][0], torch.tensor([.5], device='cuda', dtype=torch.bfloat16), mode)
                flows.append(flow.cpu().numpy())
                decoded = []
                token = state_token(c, mode)
                for noise in c['noises']:
                    x = model.forward_flow_action_full(inputs_embeds=c['slow'], position_ids=c['pos'],
                        noise=noise.clone(), attention_mask=c['attention'], fast_embeds=c['fast'], state_embeds=token, num_steps=10)
                    assert x.shape == (1, 16, 7) and torch.isfinite(x).all()
                    decoded.append(.5 * (x.float().cpu().numpy()[0] + 1) * (policy.hi - policy.lo + 1e-8) + policy.lo)
                predictions.append(np.stack(decoded))
        predicted = np.stack(predictions)
        expert = np.stack([c['raw'] for c in caches])
        valid = np.stack([c['mask'][0, :, 0].cpu().numpy() for c in caches])
        np.savez_compressed(out / 'decoded_chunks.npz', predicted_action_raw=predicted, expert_action_raw=expert, valid=valid,
                            flow_mse_channels=np.stack(flows), current_state_raw=np.asarray(state_values))
        result = dict(mode=mode, decoding_noise_repeats=3, seconds=time.perf_counter() - begin, summaries={})
        for split in ['train', 'validation']:
            for phase in ['all', 'grasp', 'lift', 'insert', 'retract_open']:
                ids = [i for i, c in enumerate(caches) if c['metadata']['split'] == split
                       and (phase == 'all' or c['metadata']['phase_for_selection_only'] == phase)]
                rows = []
                for i in ids:
                    mask = valid[i]
                    # Preserve [noise, valid_frame, channel] index ordering.
                    error = predicted[i][:, mask, :] - expert[i][mask][None]
                    rows.append(dict(joint_rmse_rad=float(np.sqrt(np.mean(error[:, :, :6] ** 2))),
                        gripper_raw_mae=float(np.abs(error[:, :, 6]).mean()),
                        gripper_slider_command_mae_mm=float(np.abs(error[:, :, 6]).mean() * 7),
                        gripper_open_closed_accuracy=float(((predicted[i][:, mask, 6] >= .008 / .007) ==
                                                            (expert[i][mask, 6][None] >= .008 / .007)).mean()),
                        predicted_gripper_raw_mean=float(predicted[i][:, mask, 6].mean()),
                        expert_gripper_raw_mean=float(expert[i][mask, 6].mean()),
                        prediction_gripper_noise_std_raw=float(predicted[i][:, mask, 6].std(axis=0).mean())))
                result['summaries'][split + '/' + phase] = dict(anchors=len(ids),
                    fixed_tau05_flow_mse=float(np.stack(flows)[ids].mean()),
                    fixed_tau05_flow_mse_channels=np.stack(flows)[ids].mean(0).tolist(),
                    **{key: float(np.mean([r[key] for r in rows])) for key in rows[0]})
        write(out / 'evaluation.json', result)
        print('EVALUATION', label, {s: result['summaries'][s + '/all'] for s in ['train', 'validation']}, flush=True)
        return result

    # Diagnose the existing model before any new parameter update, across all
    # four sampled phases and three fixed independent flow noises per anchor.
    baseline = evaluate('rgb_only_before', 'rgb_only')
    with torch.no_grad():
        c = train[0]
        tau = torch.tensor([.5], device='cuda', dtype=torch.bfloat16)
        report['initial_actual_vs_masked_velocity_max_abs_difference'] = float((velocity(c, c['noises'][0], tau, 'actual').float() - velocity(c, c['noises'][0], tau, 'masked_zero').float()).abs().max())
    report['initial_parameters_identical_across_conditions'] = True
    report['baseline'] = baseline
    write(OUT / 'report.json', report)
    outcomes = {}
    for mode in ['masked_zero', 'actual']:
        branch = OUT / mode
        branch.mkdir()
        with torch.no_grad():
            for n, p in parameters.items():
                p.copy_(initial[n].to(p.device))
        model.zero_grad(set_to_none=True)
        masters = {n: torch.nn.Parameter(p.detach().float().clone()) for n, p in parameters.items()}
        with torch.no_grad():
            for n, p in masters.items():
                if n in predecessor['fp32_master_state_dict']:
                    p.copy_(predecessor['fp32_master_state_dict'][n].to(p.device))
        optimizer = torch.optim.AdamW(list(masters.values()), lr=.0003, weight_decay=.01)
        rng = np.random.default_rng(424242)
        noise_generator = torch.Generator(device='cuda').manual_seed(424242)
        order, history = rng.permutation(32).tolist(), []
        begin = time.perf_counter()
        report.update(status='state_ablation_training', active_branch=mode)
        write(OUT / 'report.json', report)
        for step in range(512):
            assert time.perf_counter() - begin < 1200, '20 minute wall cap per branch'
            model.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
            value = 0.
            for micro in range(2):
                flat = 2 * step + micro
                if flat and flat % 32 == 0:
                    order = rng.permutation(32).tolist()
                c = train[order[flat % 32]]
                noise = torch.randn(c['clean'].shape, device='cuda', dtype=torch.bfloat16, generator=noise_generator)
                tau = torch.rand((1,), device='cuda', generator=noise_generator).clamp(.05, .95).to(torch.bfloat16)
                losses = loss_channels(c, noise, tau, mode)
                loss = losses.mean()
                assert torch.isfinite(loss)
                (loss / 2).backward()
                value += float(loss.detach()) / 2
            for n, p in parameters.items():
                assert p.grad is not None and torch.isfinite(p.grad).all(), ('Invalid gradient', mode, n)
                masters[n].grad = p.grad.float().clone()
            norm = torch.nn.utils.clip_grad_norm_(list(masters.values()), 1.)
            assert torch.isfinite(norm)
            state_grad = {n: float(p.grad.float().norm()) for n, p in parameters.items() if n.startswith('state_embedder.')}
            optimizer.step()
            with torch.no_grad():
                for n, p in parameters.items():
                    p.copy_(masters[n].to(p.dtype))
            history.append(dict(step=step + 1, flow_loss=value, grad_norm=float(norm), state_gradient_norms=state_grad))
            if (step + 1) % 32 == 0:
                report['optimizer_steps_by_branch'][mode] = step + 1
                report.update(latest_loss=value, branch_fit_seconds=time.perf_counter() - begin)
                write(OUT / 'report.json', report)
                print('STATE_BRANCH_UPDATE', mode, step + 1, value, report['branch_fit_seconds'], flush=True)
        model.zero_grad(set_to_none=True)
        fit_seconds = time.perf_counter() - begin
        result = evaluate(mode + '_after', mode)
        # Current-state swap is a reporting diagnostic; no parameters are updated.
        swapped_losses = []
        with torch.no_grad():
            for i, c in enumerate(caches):
                other = caches[(i + 4) % 32 + (32 if i >= 32 else 0)]
                swapped = dict(c, state_norm=other['state_norm'])
                swapped_losses.append(float(loss_channels(swapped, c['noises'][0], torch.tensor([.5], device='cuda', dtype=torch.bfloat16), mode).mean()))
        result['different_episode_state_flow_mse_by_split'] = {s: float(np.mean([swapped_losses[i] for i, c in enumerate(caches) if c['metadata']['split'] == s])) for s in ['train', 'validation']}
        write(OUT / (mode + '_after/evaluation.json'), result)
        adapter = {k: v for k, v in predecessor.items() if k not in ['optimizer', 'state_dict', 'fp32_master_state_dict']}
        adapter.update(format='b601.native7.state_action_lora_adapter.v3',
            state_dict={n: p.detach().cpu().clone() for n, p in parameters.items()},
            fp32_master_state_dict={n: p.detach().cpu().clone() for n, p in masters.items()},
            optimizer=optimizer.state_dict(), optimizer_steps=512, state_adapter_config=state_config,
            state_input_mode=mode, state_normalization=state_stats, state_normalization_mode='affine_q01q99_clipped', trainable_names=sorted(parameters),
            observation_schema='b601.rgb2.current_measured_native7_state.notouch.v1',
            predecessor_adapter=str(PREDECESSOR / 'boundary_adapter.pt'),
            predecessor_adapter_sha256=hashlib.sha256((PREDECESSOR / 'boundary_adapter.pt').read_bytes()).hexdigest())
        checkpoint = branch / 'state_adapter.pt'
        torch.save(adapter, checkpoint)
        c = caches[34]
        with torch.no_grad():
            expected = velocity(c, c['noises'][0], torch.tensor([.5], device='cuda', dtype=torch.bfloat16), mode).clone()
            for p in parameters.values():
                p.zero_()
            restored = torch.load(checkpoint, map_location='cpu', weights_only=True)
            assert set(restored['state_dict']) == set(parameters)
            for n, p in parameters.items():
                p.copy_(restored['state_dict'][n].to(p.device))
            actual = velocity(c, c['noises'][0], torch.tensor([.5], device='cuda', dtype=torch.bfloat16), mode)
            reload_error = float((actual.float() - expected.float()).abs().max())
            assert reload_error == 0.
        hashes = {n: hashlib.sha256(p.detach().float().cpu().numpy().tobytes()).hexdigest() for n, p in parameters.items()}
        changed = [n for n in parameters if hashes[n] != initial_hash[n]]
        assert 'state_embedder.mlp.fc2.bias' in changed
        if mode == 'actual':
            assert 'state_embedder.mlp.fc1.weight' in changed
        else:
            assert all(h['state_gradient_norms']['state_embedder.mlp.fc1.weight'] == 0. for h in history), 'Masked input had nonzero input-weight gradients'
        write(branch / 'training_history.json', history)
        outcomes[mode] = dict(status='complete', checkpoint=str(checkpoint), fit_seconds=fit_seconds,
            checkpoint_bytes=checkpoint.stat().st_size, reload_max_abs_error=reload_error,
            changed_tensor_count=len(changed), state_adapter_changed_keys=[n for n in changed if n.startswith('state_embedder.')],
            evaluation=result)
        write(branch / 'report.json', outcomes[mode])
        report['outcomes'] = outcomes
        write(OUT / 'report.json', report)
        del optimizer, masters, restored, adapter
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    assert not policy.active_tactile_calls
    assert source_stat == (policy.source_path.stat().st_size, policy.source_path.stat().st_mtime_ns)
    report.update(status='complete', active_branch=None, outcomes=outcomes, all_training_stopped=True,
        original_checkpoint_stat_unchanged=True, active_tactile_calls=0,
        peak_cuda_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        total_seconds=time.perf_counter() - start, completed_at=datetime.datetime.now().isoformat())
    write(OUT / 'report.json', report)
    print('STATE_ABLATION_COMPLETE', str(OUT), flush=True)
except Exception as error:
    report.update(status='failed', error=repr(error), traceback=traceback.format_exc())
    write(OUT / 'report.json', report)
    traceback.print_exc()
    raise
