# Table IV：消融实验完整命令归档

## 实验设置

- 数据集：CIFAR-10
- 模型：AlexNet
- 数据划分：IID
- 随机种子：42、43、44
- 通信轮数：100
- 客户端：10
- 本地更新步数：40
- 程序内部设备：`cuda:0`
- 日志目录：`钱开苹ISPA2026/logs/table4.logs`
- 结果目录：`钱开苹ISPA2026/results/paper_table4_ablation`

本归档运行 8 组消融配置，每组运行 seeds 42、43、44，共 24 次实验：固定指定层、动态选层固定 K、动态选层动态 K、DynaHybrid 估计 1/40 次、全模型 FedSophia 估计 1/40 次，以及 Low-score Selection。

> 原始 `fedsophia` 在 `local_steps=40` 时就是全模型 40 次 Hessian 估计，不需要另建 `fedsophia_est40` 算法入口。

## 在 screen 中运行

```bash
screen -S table4_ablation
```

进入 screen 后，完整复制执行：

```bash
cd "/home/qkp/Dynahybrid/钱开苹ISPA2026/code"

export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOG_DIR="../logs/table4.logs"
RESULT_DIR="../results/paper_table4_ablation"

mkdir -p "${LOG_DIR}"
mkdir -p "${RESULT_DIR}"

set -o pipefail

run_table4() {
  local algo="$1"
  local tag="$2"
  local log_prefix="$3"
  local seed="$4"
  local selection_strategy="$5"
  local k_strategy="$6"
  local fixed_k="$7"
  local min_k="$8"
  local max_k="$9"
  local hessian_estimates="${10}"
  local fixed_layers="${11}"

  local output_dir="${RESULT_DIR}/${tag}_seed_${seed}"
  local log_file="${LOG_DIR}/${log_prefix}_seed${seed}.log"

  mkdir -p "${output_dir}"

  echo "========== Table IV | ${tag} | ${algo} | seed ${seed} | GPU 1 =========="

  python main.py \
    --dataset cifar10 \
    --model alexnet \
    --partition iid \
    --algos "${algo}" \
    --rounds 100 \
    --clients 10 \
    --local_steps 40 \
    --batch_size 128 \
    --test_batch_size 256 \
    --train_subset 50000 \
    --test_subset 10000 \
    --seed "${seed}" \
    --data_dir ../datasets \
    --fedavg_lr 0.05 \
    --fedprox_mu 0.01 \
    --max_grad_norm 0 \
    --lr_schedule constant \
    --lr_milestones 50,75 \
    --lr_decay_gamma 0.2 \
    --sophia_lr 0.01 \
    --sophia_lr_schedule constant \
    --weight_decay 0.0001 \
    --image_size 224 \
    --beta1 0.9 \
    --beta2 0.95 \
    --epsilon 1e-8 \
    --rho 0.003 \
    --tau 10 \
    --coverage_threshold 0.6 \
    --first_score_round 2 \
    --score_interval 10 \
    --min_k "${min_k}" \
    --max_k "${max_k}" \
    --selection_strategy "${selection_strategy}" \
    --k_strategy "${k_strategy}" \
    --fixed_k "${fixed_k}" \
    --fixed_layers "${fixed_layers}" \
    --hybrid_hessian_scope selected \
    --hybrid_hessian_estimates "${hessian_estimates}" \
    --hybrid_track_m_for_all_layers true \
    --hybrid_warmup_hessian_round1 false \
    --print_every_round true \
    --save_csv true \
    --output_dir "${output_dir}" \
    --device cuda:0 \
    --grouping_mode 8groups \
    --num_workers 2 \
    --target_accuracy 0.84 \
    2>&1 | tee "${log_file}"

  local status=${PIPESTATUS[0]}
  if [ "${status}" -ne 0 ]; then
    echo "运行失败：${tag}, seed=${seed}, exit=${status}"
    return "${status}"
  fi

  echo "运行完成：${tag}, seed=${seed}"
  echo "结果目录：${output_dir}"
  echo "日志文件：${log_file}"
  return 0
}

run_all_table4() {
  local seed

  # 1. 固定指定层 fc3、fc2、fc1。manual 才会读取 --fixed_layers。
  for seed in 42 43 44
  do
    run_table4 dynahybrid_sophia \
      ranking_fixed_layers_m3 ranking_fixed_layers_m3 "${seed}" \
      manual fixed 3 3 3 1 fc3,fc2,fc1 || return $?
  done

  # 2. 动态评分选层，二阶层数固定为 K=3。
  for seed in 42 43 44
  do
    run_table4 dynahybrid_sophia \
      dynamic_k_fixed_k3_cifar10_alexnet dynamic_k_fixed_k3_cifar10_alexnet "${seed}" \
      dynamic fixed 3 3 3 1 "" || return $?
  done

  # 3. 动态评分选层，二阶层数动态变化，K in [2,4]。
  for seed in 42 43 44
  do
    run_table4 dynahybrid_sophia \
      dynamic_k_dynamic_k_cifar10_alexnet dynamic_k_dynamic_k_cifar10_alexnet "${seed}" \
      dynamic dynamic 3 2 4 1 "" || return $?
  done

  # 4. DynaHybrid-Sophia：每次 Hessian 刷新估计1次。
  for seed in 42 43 44
  do
    run_table4 dynahybrid_sophia \
      DH_1_estimate DH_1_estimate "${seed}" \
      dynamic dynamic 3 2 4 1 "" || return $?
  done

  # 5. DynaHybrid-Sophia：每次 Hessian 刷新估计40次。
  for seed in 42 43 44
  do
    run_table4 dynahybrid_sophia \
      DH_40_estimates DH_40_estimates "${seed}" \
      dynamic dynamic 3 2 4 40 "" || return $?
  done

  # 6. 全模型 FedSophia：每次 Hessian 刷新估计1次。
  for seed in 42 43 44
  do
    run_table4 fedsophia_est1 \
      full_fedsophia_1_estimate FS_1_estimate "${seed}" \
      dynamic dynamic 3 2 4 1 "" || return $?
  done

  # 7. 全模型 FedSophia：每次 Hessian 刷新估计40次。
  # 原始 fedsophia 在 local_steps=40 时就是这一配置。
  for seed in 42 43 44
  do
    run_table4 fedsophia \
      full_fedsophia_40_estimates FS_40_estimate "${seed}" \
      dynamic dynamic 3 2 4 1 "" || return $?
  done

  # 8. Low-score Selection：选择评分最低的层执行二阶更新。
  for seed in 42 43 44
  do
    run_table4 dynahybrid_sophia \
      low_score_selection low_score_selection "${seed}" \
      low_score dynamic 3 2 4 1 "" || return $?
  done

  return 0
}

if run_all_table4
then
  echo "========== Table IV 全部24次消融实验运行完成 =========="
else
  status=$?
  echo "========== Table IV 实验中止，退出码：${status} =========="
fi
```

## screen 操作

后台继续运行：按 `Ctrl+A`，松开后按 `D`。

重新进入：

```bash
screen -r table4_ablation
```

查看 screen：

```bash
screen -ls
```

## 日志文件对应关系

| 消融项目 | 算法入口 | 日志文件 |
|---|---|---|
| 固定 `fc3,fc2,fc1` | `dynahybrid_sophia` | `ranking_fixed_layers_m3_seed{42,43,44}.log` |
| 动态选层、固定 K=3 | `dynahybrid_sophia` | `dynamic_k_fixed_k3_cifar10_alexnet_seed{42,43,44}.log` |
| 动态选层、动态 K | `dynahybrid_sophia` | `dynamic_k_dynamic_k_cifar10_alexnet_seed{42,43,44}.log` |
| DynaHybrid 估计1次 | `dynahybrid_sophia` | `DH_1_estimate_seed{42,43,44}.log` |
| DynaHybrid 估计40次 | `dynahybrid_sophia` | `DH_40_estimates_seed{42,43,44}.log` |
| 全模型 FedSophia 估计1次 | `fedsophia_est1` | `FS_1_estimate_seed{42,43,44}.log` |
| 全模型 FedSophia 估计40次 | 原始 `fedsophia` | `FS_40_estimate_seed{42,43,44}.log` |
| Low-score Selection | `dynahybrid_sophia` | `low_score_selection_seed{42,43,44}.log` |

## 本归档修正内容

1. 所有循环均使用 `${seed}`，不再将随机种子错误写死为 42。
2. 从 `code` 目录运行，数据、日志和结果统一使用 `../` 相对路径。
3. 日志统一保存到 `../logs/table4.logs`，文件名与现有目录一致。
4. 手动固定 `fc3,fc2,fc1` 使用 `selection_strategy=manual`，确保 `--fixed_layers` 生效。
5. 新增 `fedsophia_est1` 的三组随机种子实验。
6. 全模型40次估计使用原始 `fedsophia`，不使用重复的 `fedsophia_est40`。
7. 补充 Low-score Selection 三组随机种子实验。
8. 任意实验失败后停止后续实验，避免忽略错误。
