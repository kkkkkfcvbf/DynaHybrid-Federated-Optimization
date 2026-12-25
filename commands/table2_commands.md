# Table II：计算开销（FLOPs）实验命令归档

## 1. 实验范围

- 数据集：MNIST、CIFAR-10、CIFAR-100
- 模型：AlexNet、ResNet-18、GoogLeNet
- 算法：FedAvg、FedProx、FedSophia、DynaHybrid-Sophia
- 随机种子：42、43、44
- 通信轮数：100
- 客户端数量：10
- 每个客户端本地更新步数：40
- 数据划分：IID
- GPU：物理 GPU 0；程序内部使用 `cuda:0`
- 共运行：3 个数据集 × 3 个模型 × 3 个随机种子 = 27 组

每组实验生成一个独立的 FLOPs 日志：

```text
logs/table2.logs/{dataset}_{model}_seed{seed}_flops.log
```

日志中既保留完整运行过程，也在末尾归档四个算法各自的
`*_compute_summary.csv` 内容。制作 Table II 时，以结果目录中的原始
`*_compute_summary.csv` 为准，`_flops.log` 用于检查和归档。

## 2. 进入 screen

在普通服务器上执行：

```bash
screen -S table2_flops
```

进入 screen 后，完整复制并执行下面的命令。

## 3. 完整实验命令

```bash
cd "/home/qkp/Dynahybrid/钱开苹ISPA2026/code"

export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p ../logs/table2.logs
mkdir -p ../results/paper_table2_flops

set -o pipefail

run_table2() {
  dataset="$1"
  model="$2"
  seed="$3"
  train_subset="$4"
  fedavg_lr="$5"
  fedprox_mu="$6"
  lr_schedule="$7"
  sophia_lr="$8"
  min_k="$9"
  max_k="${10}"
  target_accuracy="${11}"

  output_dir="../results/paper_table2_flops/${dataset}_${model}_seed_${seed}"
  flops_log="../logs/table2.logs/${dataset}_${model}_seed${seed}_flops.log"

  mkdir -p "${output_dir}"

  {
    echo "================================================================"
    echo "Table II FLOPs experiment"
    echo "dataset=${dataset}"
    echo "model=${model}"
    echo "seed=${seed}"
    echo "partition=iid"
    echo "algorithms=fedavg,fedprox,fedsophia,dynahybrid_sophia"
    echo "output_dir=${output_dir}"
    echo "================================================================"

    python main.py \
      --dataset "${dataset}" \
      --model "${model}" \
      --partition iid \
      --algos fedavg,fedprox,fedsophia,dynahybrid_sophia \
      --rounds 100 \
      --clients 10 \
      --local_steps 40 \
      --batch_size 128 \
      --test_batch_size 256 \
      --train_subset "${train_subset}" \
      --test_subset 10000 \
      --seed "${seed}" \
      --data_dir ../datasets \
      --fedavg_lr "${fedavg_lr}" \
      --fedprox_mu "${fedprox_mu}" \
      --max_grad_norm 0 \
      --lr_schedule "${lr_schedule}" \
      --lr_milestones 50,75 \
      --lr_decay_gamma 0.2 \
      --sophia_lr "${sophia_lr}" \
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
      --selection_strategy dynamic \
      --k_strategy dynamic \
      --fixed_k 3 \
      --fixed_layers "" \
      --hybrid_hessian_scope selected \
      --hybrid_hessian_estimates 1 \
      --hybrid_track_m_for_all_layers true \
      --hybrid_warmup_hessian_round1 false \
      --print_every_round true \
      --save_csv true \
      --output_dir "${output_dir}" \
      --device cuda:0 \
      --grouping_mode 8groups \
      --num_workers 2 \
      --target_accuracy "${target_accuracy}"

    run_status=$?

    echo
    echo "================================================================"
    echo "Table II compute summaries"
    echo "dataset=${dataset}, model=${model}, seed=${seed}"
    echo "================================================================"

    for algo in fedavg fedprox fedsophia dynahybrid_sophia
    do
      compute_csv="${output_dir}/${algo}_compute_summary.csv"

      echo
      echo "==================== ${algo} ===================="

      if [ -f "${compute_csv}" ]; then
        cat "${compute_csv}"
      else
        echo "缺少计算量汇总文件：${compute_csv}"
      fi
    done

    echo
    if [ "${run_status}" -eq 0 ]; then
      echo "实验完成：${dataset} + ${model} + seed ${seed}"
    else
      echo "实验失败：${dataset} + ${model} + seed ${seed}"
      echo "退出码：${run_status}"
    fi

    exit "${run_status}"
  } 2>&1 | tee "${flops_log}"

  status=${PIPESTATUS[0]}

  if [ "${status}" -ne 0 ]; then
    echo "停止后续实验：${dataset} + ${model} + seed ${seed} 运行失败"
    return "${status}"
  fi

  echo "FLOPs 日志已保存：${flops_log}"
  return 0
}

run_all_table2() {
  for seed in 42 43 44
  do
    echo "========== MNIST + AlexNet | seed ${seed} =========="
    run_table2 mnist alexnet "${seed}" 60000 0.10 0.001 constant 0.05 2 4 0.98 || return $?

    echo "========== CIFAR-10 + AlexNet | seed ${seed} =========="
    run_table2 cifar10 alexnet "${seed}" 50000 0.05 0.01 constant 0.01 2 4 0.84 || return $?

    echo "========== CIFAR-100 + AlexNet | seed ${seed} =========="
    run_table2 cifar100 alexnet "${seed}" 50000 0.10 0.001 constant 0.01 2 4 0.50 || return $?

    echo "========== MNIST + ResNet-18 | seed ${seed} =========="
    run_table2 mnist resnet18 "${seed}" 60000 0.10 0.01 constant 0.05 1 3 0.98 || return $?

    echo "========== CIFAR-10 + ResNet-18 | seed ${seed} =========="
    run_table2 cifar10 resnet18 "${seed}" 50000 0.05 0.01 multistep 0.05 1 3 0.84 || return $?

    echo "========== CIFAR-100 + ResNet-18 | seed ${seed} =========="
    run_table2 cifar100 resnet18 "${seed}" 50000 0.10 0.001 multistep 0.05 1 3 0.50 || return $?

    echo "========== MNIST + GoogLeNet | seed ${seed} =========="
    run_table2 mnist googlenet "${seed}" 60000 0.10 0.001 constant 0.01 1 3 0.98 || return $?

    echo "========== CIFAR-10 + GoogLeNet | seed ${seed} =========="
    run_table2 cifar10 googlenet "${seed}" 50000 0.05 0.01 multistep 0.05 1 3 0.84 || return $?

    echo "========== CIFAR-100 + GoogLeNet | seed ${seed} =========="
    run_table2 cifar100 googlenet "${seed}" 50000 0.05 0.001 multistep 0.05 1 3 0.60 || return $?
  done
}

if run_all_table2
then
  echo "========== Table II 全部27组实验运行完成 =========="
else
  status=$?
  echo "========== Table II 实验中止，退出码：${status} =========="
fi
```

## 4. screen 操作

让实验留在后台继续运行：

```text
按 Ctrl+A，松开后再按 D
```

查看 screen：

```bash
screen -ls
```

重新进入：

```bash
screen -r table2_flops
```

如果显示该 screen 已连接到其他终端：

```bash
screen -D -r table2_flops
```

## 5. 输出文件

每组实验的结果目录为：

```text
results/paper_table2_flops/{dataset}_{model}_seed_{seed}/
```

其中包含：

```text
fedavg_compute_summary.csv
fedprox_compute_summary.csv
fedsophia_compute_summary.csv
dynahybrid_sophia_compute_summary.csv
```

27个归档日志保存在：

```text
logs/table2.logs/
```

文件名包括：

```text
mnist_alexnet_seed42_flops.log
mnist_alexnet_seed43_flops.log
mnist_alexnet_seed44_flops.log
mnist_resnet18_seed42_flops.log
mnist_resnet18_seed43_flops.log
mnist_resnet18_seed44_flops.log
mnist_googlenet_seed42_flops.log
mnist_googlenet_seed43_flops.log
mnist_googlenet_seed44_flops.log
cifar10_alexnet_seed42_flops.log
cifar10_alexnet_seed43_flops.log
cifar10_alexnet_seed44_flops.log
cifar10_resnet18_seed42_flops.log
cifar10_resnet18_seed43_flops.log
cifar10_resnet18_seed44_flops.log
cifar10_googlenet_seed42_flops.log
cifar10_googlenet_seed43_flops.log
cifar10_googlenet_seed44_flops.log
cifar100_alexnet_seed42_flops.log
cifar100_alexnet_seed43_flops.log
cifar100_alexnet_seed44_flops.log
cifar100_resnet18_seed42_flops.log
cifar100_resnet18_seed43_flops.log
cifar100_resnet18_seed44_flops.log
cifar100_googlenet_seed42_flops.log
cifar100_googlenet_seed43_flops.log
cifar100_googlenet_seed44_flops.log
```

## 6. 本归档修正内容

- 算法名统一使用 `dynahybrid_sophia`。
- AlexNet、ResNet-18、GoogLeNet 均使用当前代码支持的 `8groups` 配置。
- 从 `code` 目录运行，因此数据、日志和结果均使用 `../` 指向项目根目录。
- Table II 覆盖 MNIST、CIFAR-10、CIFAR-100 的全部27组实验。
- 每组实验都生成独立的 `_flops.log`。
- `_flops.log` 末尾写入四个算法的 `compute_summary.csv` 内容。
- DynaHybrid-Sophia 主实验固定使用每次刷新1次 Hessian 估计：`--hybrid_hessian_estimates 1`。
