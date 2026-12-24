"""Offline T-Rex midtrain + explicit B601 boundary adapter inference.

The returned targets are denormalized Native7 raw coordinates. They are not
Cartesian poses, gripper gap metres, or hardware-calibrated commands.
V1/V2 accept RGB only. Explicit V3 adapters additionally require measured
pre-action Native7 state. No phase, material, geometry or tactile is accepted.
"""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import json
import os
import sys
import time

W = Path('./workspace/b601_isaac_workflow')
T = Path('./workspace/T-Rex')
SCHEMA = 'b601.isaac_native_joint6_rawgripper.rgb2.notouch.v1'
BOUNDARY = {'x_embedder.mlp.fc1.weight', 'x_embedder.mlp.fc1.bias',
            'final_layer.mlp.fc2.weight', 'final_layer.mlp.fc2.bias'}
SHAPE_CHANGES = {'x_embedder.mlp.fc1.weight', 'final_layer.mlp.fc2.weight', 'final_layer.mlp.fc2.bias',
                 'final_layer_tactile.mlp.fc2.weight', 'final_layer_tactile.mlp.fc2.bias'}
FRESH = SHAPE_CHANGES | {'x_embedder.mlp.fc1.bias'}
REMOVALS = ('deform_encoder.', 'deform_proj.', 'tactile_code_embedder.', 'tactile_vqvae.', 'tacf6_vqvae_')


class Native7Policy:
    def __init__(self, adapter_path, seed=42):
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled',
                          HF_HUB_DISABLE_TELEMETRY='1')
        sys.path[:0] = [str(W), str(T)]
        import numpy as np
        import torch
        from transformers import AutoProcessor
        from qwen_vla import split_slow_fast_embeds, extend_position_ids_for_flare
        self.np, self.torch = np, torch
        self.split_embeds, self.extend_positions = split_slow_fast_embeds, extend_position_ids_for_flare
        torch.set_num_threads(8)
        torch.manual_seed(42)  # Same declared initialization as the fitted adapter.
        from resource_runtime import record_gpu_capacity
        record_gpu_capacity(torch)
        self.adapter_path = Path(adapter_path)
        adapter = torch.load(self.adapter_path, map_location='cpu', weights_only=True)
        assert adapter['format'] in ['b601.native7.boundary_adapter.v1', 'b601.native7.action_lora_adapter.v2',
                                     'b601.native7.state_action_lora_adapter.v3',
                                     'b601.native7.state_action_representation_adapter.v4']
        assert adapter['schema'] == SCHEMA
        self.has_state_adapter = adapter['format'] in ['b601.native7.state_action_lora_adapter.v3',
                                                      'b601.native7.state_action_representation_adapter.v4']
        self.action_representation = 'absolute_native7'
        if adapter['format'] == 'b601.native7.state_action_representation_adapter.v4':
            from native7_action_codec import MODES
            self.action_representation = adapter['action_representation']
            assert self.action_representation in MODES and adapter['executor_action_schema'] == SCHEMA
        is_lora = adapter['format'] != 'b601.native7.boundary_adapter.v1'
        if not is_lora:
            assert set(adapter['state_dict']) == BOUNDARY
        assert set(adapter['declared_fresh_keys']) == FRESH
        assert adapter['fresh_initialization_seed'] == 42
        ckpt = T / 'ckpts'
        source_path = ckpt / 'model.pt'
        assert source_path.resolve() == Path(adapter['source_checkpoint']).resolve()
        self.source_stat = (source_path.stat().st_size, source_path.stat().st_mtime_ns)
        assert self.source_stat == (adapter['source_checkpoint_size'], adapter['source_checkpoint_mtime_ns'])
        self.source_path = source_path
        args = SimpleNamespace(**json.loads((ckpt / 'training_args.json').read_text()))
        args.action_dim, args.disable_tactile, args.use_robot_state = 7, 1, 0
        args.use_tactile_vec = args.use_tactile_deform = args.use_tactile_code = args.use_tactile_vqvae = 0
        spec = importlib.util.spec_from_file_location('b601_runtime_reference', W / 'reference/trex_inference_reference.py')
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        try:
            torch.set_default_dtype(torch.bfloat16)
            model = ref._build_qwen3vl_from_config(str(ckpt / 'config.json'), args)
        finally:
            torch.set_default_dtype(torch.float32)
        source = torch.load(source_path, map_location='cpu', weights_only=True, mmap=True)
        source = source.get('state_dict', source)
        target = model.state_dict()
        merged, changed = {}, set()
        for key, tensor in target.items():
            assert key in source, ('Undeclared target key', key)
            if source[key].shape != tensor.shape:
                changed.add(key)
            if key in FRESH:
                fresh = torch.empty(tensor.shape, dtype=torch.float32)
                torch.nn.init.xavier_uniform_(fresh) if fresh.ndim >= 2 else torch.nn.init.zeros_(fresh)
                merged[key] = fresh.to(tensor.dtype)
            else:
                assert source[key].shape == tensor.shape, ('Undeclared mismatch', key)
                merged[key] = source[key]
        assert changed == SHAPE_CHANGES
        removed = set(source) - set(target)
        assert all(k.startswith(REMOVALS) for k in removed)
        for name in BOUNDARY:
            tensor = adapter['state_dict'][name]
            assert tensor.shape == merged[name].shape and torch.isfinite(tensor).all()
            merged[name] = tensor
        model.load_state_dict(merged, strict=True, assign=True)
        del source, target, merged
        if is_lora:
            from native7_action_lora import attach_action_lora
            cfg = adapter['action_lora_config']
            torch.manual_seed(adapter['lora_initialization_seed'])
            attached = attach_action_lora(model, {k: cfg[k] for k in ['rank', 'alpha', 'last_layers']})
            assert attached == cfg
            required = BOUNDARY | {n for n, p in model.named_parameters() if n.endswith(('.lora_A', '.lora_B'))}
            if self.has_state_adapter:
                from native7_state_adapter import attach_state_adapter
                assert attach_state_adapter(model, adapter['state_adapter_config']) == adapter['state_adapter_config']
                required |= {n for n, p in model.named_parameters() if n.startswith('state_embedder.')}
                self.state_input_mode = adapter['state_input_mode']
                self.state_normalization_mode = adapter['state_normalization_mode']
                assert self.state_normalization_mode in ['affine_q01q99_clipped', 'affine_q01q99_unclipped']
                assert self.state_input_mode in ['actual', 'masked_zero']
                self.state_lo, self.state_hi = [np.asarray(adapter['state_normalization'][k]) for k in ['q01', 'q99']]
                assert self.state_lo.shape == self.state_hi.shape == (7,) and (self.state_hi > self.state_lo).all()
            assert set(adapter['state_dict']) == required == set(adapter['trainable_names'])
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name in required:
                        tensor = adapter['state_dict'][name]
                        assert tensor.shape == parameter.shape and torch.isfinite(tensor).all()
                        parameter.copy_(tensor)
        self.model = model.eval().requires_grad_(False).to('cuda', dtype=torch.bfloat16)
        self.processor = AutoProcessor.from_pretrained(str(ckpt / 'processor'), local_files_only=True)
        self.lo, self.hi = [np.asarray(adapter['normalization'][k]) for k in ['q01', 'q99']]
        assert self.lo.shape == self.hi.shape == (7,) and (self.hi > self.lo).all()
        self.generator = torch.Generator(device='cuda').manual_seed(seed)
        self.last_diagnostics = {}
        self.active_tactile_calls = []
        def guard(module, args, name):
            if any(torch.is_tensor(x) and x.numel() for x in args):
                self.active_tactile_calls.append(name)
                raise RuntimeError('Unexpected active tactile input: ' + name)
        self.handles = [m.register_forward_pre_hook(lambda m, a, n=n: guard(m, a, n))
                        for n, m in model.named_modules() if n.endswith('_tactile') or n == 'final_layer_tactile']

    def predict(self, images, noise=None, *, state_raw=None):
        np, torch, model = self.np, self.torch, self.model
        from PIL import Image
        assert set(images) == {'global', 'wrist'}
        assert all(x.shape == (384, 384, 3) and x.dtype == np.uint8 for x in images.values())
        if self.has_state_adapter:
            assert state_raw is not None, 'This adapter requires measured pre-action Native7 state'
            state_raw = np.asarray(state_raw, dtype=float)
            assert state_raw.shape == (7,) and np.isfinite(state_raw).all()
        else:
            assert state_raw is None, 'RGB-only adapter must not silently accept state input'
        content = [{'type': 'image'}, {'type': 'text', 'text': '抓取电线，将端头插入孔内，张爪并退爪，使线端保持在孔内。'}, {'type': 'image'}]
        text = self.processor.apply_chat_template([{'role': 'user', 'content': content}],
                                                  tokenize=False, add_generation_prompt=True)
        start = time.perf_counter()
        batch = self.processor(text=text, images=[Image.fromarray(images[v]) for v in ['global', 'wrist']],
                               return_tensors='pt', padding=False)
        ids, attention, grid = batch.input_ids.cuda(), batch.attention_mask.cuda(), batch.image_grid_thw.cuda()
        with torch.no_grad():
            embedded = model.prepare_inputs_embeds(input_ids=ids,
                pixel_values=batch.pixel_values.cuda().to(torch.bfloat16), image_grid_thw=grid)
            merge = model.visual.spatial_merge_size
            nt = int(grid[0, 0] * (grid[0, 1] // merge) * (grid[0, 2] // merge))
            slow, fast = self.split_embeds(embedded, ids, model.image_token_id, nt)
            pos, _ = model.get_rope_index(input_ids=ids, image_grid_thw=grid, attention_mask=attention)
            pos = pos[:, :, :slow.shape[1]]
            if model.n_flare_tokens:
                slow = torch.cat([slow, model.flare_queries.expand(1, -1, -1)], dim=1)
                pos = self.extend_positions(pos, model.n_flare_tokens)
            if noise is None:
                noise = torch.randn((1, 16, 7), device='cuda', dtype=torch.bfloat16, generator=self.generator)
            else:
                noise = torch.as_tensor(noise, device='cuda', dtype=torch.bfloat16)
            assert noise.shape == (1, 16, 7)
            state_embeds = None
            if self.has_state_adapter:
                values = 2 * (state_raw - self.state_lo) / (self.state_hi - self.state_lo + 1e-8) - 1
                if self.state_normalization_mode == 'affine_q01q99_clipped':
                    values = np.clip(values, -1, 1)
                if self.state_input_mode == 'masked_zero':
                    values = np.zeros(7)
                state_embeds = model.state_embedder(torch.tensor(values, device='cuda', dtype=torch.bfloat16)[None]).unsqueeze(1)
            output = model.forward_flow_action_full(inputs_embeds=slow, position_ids=pos,
                noise=noise, attention_mask=attention, fast_embeds=fast, state_embeds=state_embeds, num_steps=10)
            normalized = output.float().cpu().numpy()[0]
        raw = .5 * (normalized + 1) * (self.hi - self.lo + 1e-8) + self.lo
        if self.action_representation != 'absolute_native7':
            from native7_action_codec import decode
            raw = decode(raw, state_raw, self.action_representation)
        assert raw.shape == (16, 7) and np.isfinite(raw).all()
        assert self.source_stat == (self.source_path.stat().st_size, self.source_path.stat().st_mtime_ns)
        self.last_diagnostics = dict(seconds=time.perf_counter() - start, output_shape=list(raw.shape),
                                     action_schema=SCHEMA, normalization='train-only affine without clipping',
                                     active_tactile_calls=len(self.active_tactile_calls),
                                     raw_gripper_is_gap_metres=False, task_success_evaluated=False)
        self.last_diagnostics.update(measured_current_state_supplied=self.has_state_adapter,
                                     state_input_mode=self.state_input_mode if self.has_state_adapter else None,
                                     internal_action_representation=self.action_representation)
        return raw

    __call__ = predict
