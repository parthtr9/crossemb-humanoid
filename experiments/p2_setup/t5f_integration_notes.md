# T5f integration notes (read-only map of sonic-k1 @c586416, 2026-12-29)

Paths relative to third_party/sonic-k1/gear_sonic/. Items marked (unverified) still need a runtime check.

## Plug-in point
- Keep `Actor` (trl/modules/actor_critic_modules.py); override `algo.config.actor.backbone._target_` with our class.
  Hydra merge keeps sibling keys, so our class receives encoders/decoders/quantizer/aux_loss_func/aux_loss_coef kwargs.
- Inside: build `UniversalTokenModule` (trl/modules/universal_token_modules.py:69) with a deep-copied env_config patched
  to G1 dims: tokenizer group dims/names, `robot.actions_dim=29`, `obs_dim_dict.actor_obs=930`. `active_encoders=[g1]`,
  `active_decoders=[g1_dyn]`, freeze_encoders/decoders/quantizer. `std` stays 22-d (K1 action space).
- Backbone must be a pure function of obs on (B,S,·): PPO update calls it on S=24 sequences. No per-step adapter state.
  The G1 29-d last-action history in the 930 vector must be rebuilt from obs (K1 last actions mapped) each call.
- forward(input_data, compute_aux_loss=False, **kwargs) -> tensor, or dict {action_mean, aux_losses, aux_loss_coef}
  when has_aux_loss. Set `++algo.config.actor.has_aux_loss=false` or return empty aux dicts. Accept `**kwargs`
  (episode_attnmask, skip_episode_attnmask from im_eval).
- Set `manager_env.commands.motion.encoder_sample_probs={g1:1,teleop:0,smpl:0}`.
- Our module must be importable at train and eval time (eval re-instantiates from saved config.yaml).
- Exp YAML outside third_party: `hydra.searchpath=[file:///abs/configs/sonic]`, defaults include
  `/exp/manager/universal_token/all_modes/sonic_k1_legs` (unverified).

## Loading G1 weights
- `algo.config.pretrained_model: {path, state_dict_key: policy_state_dict, strict, module_mapping: {"policy.actor_module.<sub>": "actor_module"}}`
  (train_agent_trl.py:433-450); expression eval'd with `policy`, `value_model`. Train only; eval never applies it.
- Do NOT use `checkpoint=` with the G1 file: std 29 vs 22 mismatch raises.
- K1 actor-only .pt keys: std(22) + actor_module.encoders.{g1,teleop,smpl}.module.{0,2,4,6,8} +
  actor_module.decoders.{g1_dyn(0..12), g1_kin(0..8)}. G1 sonic_release/last.pt keys unverified (469 MB, not downloaded).
- Saved ckpt: policy_state_dict, value_state_dict, optimizer..., state(global_step). last.pt every 50 it.

## Optimizer
- One AdamW group, lr = algo.config.actor_learning_rate (2e-5), shared by actor and critic; KL-adaptive
  (desired_kl 0.01, lr 1e-5..2e-4). Fresh critic at 2e-5 learns slowly. critic_learning_rate is not read.
- max_grad_norm 0.1 (sonic_k1), clip over all params. num_steps_per_env 24, 5 epochs, 4 minibatches.

## Obs (flat, per term history 10, oldest first (unverified), no scaling)
- actor_obs: ang_vel 30 | joint_pos_rel 10N | joint_vel_rel 10N | last_action 10N | gravity 30. G1 930, K1 720.
- tokenizer g1 encoder input: G1 640 (10 x [58+6]), K1 500 (10 x [44+6]).
  command_multi_future layout: cat(all F x N future pos, all F x N future vel) reshaped (F, 2N):
  rows 0-4 = positions for frames 2i, 2i+1; rows 5-9 = velocities. NOT [pos_t, vel_t] per row.
- Obs noise: gravity +-0.05, ang vel +-0.2, joint pos +-0.01, joint vel +-0.5.
- Critic: privileged_mf_hist, ~1277 on K1 (derived).

## Actions
- JointPositionAction, target = default + scale * a; K1_ACTION_SCALE = 0.25*effort/stiffness. Clip +-20.
- K1 default: zeros except shoulder_roll -1.3 / +1.3. G1 default: hip pitch -0.312, knee 0.669, ankle -0.363,
  elbow 0.6, shoulder roll +-0.2, shoulder pitch 0.2.

## Recipes
- sonic_k1: robot k1 (hip pitch 68 / roll 76 / yaw 38.3 / knee 112 / ankle 38.3), init std 0.5, std clamp 0.5.
- sonic_k1_legs: robot k1_real (30/35/20/40/20), DelayedImplicitActuator, delay ramp 48000 steps,
  torque_near_limit -0.5, kp/kd x U(0.9,1.1). K1_MIN/MAX_DELAY_STEPS env vars (5 ms steps, default 0/8) read at import.

## Eval (Isaac)
- `eval_agent_trl.py +checkpoint=<pt> +headless=True ++eval_callbacks=im_eval ++run_eval_loop=False ++num_envs=N
  "+manager_env/terminations=tracking/eval" ++eval_output_dir=<dir> ++use_encoder=g1
  ++manager_env.commands.motion.motion_lib_cfg.motion_file=<dir>`. Writes <dir>/metrics_eval.json.
- Official rule: anchor height 0.25, ori 1.0, EE 0.25, foot_pos_xyz 0.2 survives merge. No-foot: ~...foot_pos_xyz.
- EE names in eval yaml are G1 names; silently skipped on K1 -> only ankles checked unless overridden.
- With sonic_k1_legs config: drop randomize_actuator_gains; fix delay with K1_MIN=K1_MAX; obs noise stays on.
- No 10 s cut option in Isaac; success = not terminated before last frame. Headline: eval/success/mpjpe_l.
