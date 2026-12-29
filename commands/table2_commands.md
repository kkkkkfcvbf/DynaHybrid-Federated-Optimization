# Table II 实验命令

脚本和计数器已随包提供。先激活训练环境。

```bash
screen -S table2_flops
```

进入 screen 后运行以下命令。默认 GPU 0。按论文 IID 配置，GoogLeNet 使用 all 和 true，其余模型使用 selected 和 false。每次运行新建目录，训练中查看 *_live.log，制表使用 *_flops.log。每组包含四个算法，归档比较使用 FedSophia 和 DynaHybrid-Sophia。

```bash
# 在解压后的项目根目录执行
GPU_ID=0 bash commands/run_table2.sh
```



## 完整脚本

```bash
#!/usr/bin/env bash
set -euo pipefail
project_root=${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$project_root/code"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mode=${GOOGLENET_MODE:-all}
case "$mode" in
  all|selected) ;;
  *) echo "GOOGLENET_MODE must be all or selected" >&2; exit 2 ;;
esac
if [[ ${DRY_RUN:-0} != 1 ]]; then
  mkdir -p ../results/paper_table2_flops ../logs/table2.logs
  results=$(mktemp -d "../results/paper_table2_flops/run_${mode}_XXXXXX")
  logs="../logs/table2.logs/${results##*/}"
  mkdir "$logs"
  echo "Results: $results"
  echo "Logs: $logs"
else
  results=preview
fi

run_table2() {
  local dataset=$1 model=$2 seed=$3 train_subset=$4 fedavg_lr=$5 fedprox_mu=$6
  local lr_schedule=$7 sophia_lr=$8 min_k=$9 max_k=${10} target_accuracy=${11}
  local scope=selected warmup=false
  if [[ $model == googlenet && $mode == all ]]; then
    scope=all
    warmup=true
  fi
  local name="${dataset}_${model}_seed${seed}"
  local output_dir="$results/$name"
  local -a args=(
      --log_format flops
      --dataset "${dataset}"
      --model "${model}"
      --partition iid
      --algos fedavg,fedprox,fedsophia,dynahybrid_sophia
      --rounds 100
      --clients 10
      --local_steps 40
      --batch_size 128
      --test_batch_size 256
      --train_subset "${train_subset}"
      --test_subset 10000
      --seed "${seed}"
      --data_dir ../datasets
      --fedavg_lr "${fedavg_lr}"
      --fedprox_mu "${fedprox_mu}"
      --max_grad_norm 0
      --lr_schedule "${lr_schedule}"
      --lr_milestones 50,75
      --lr_decay_gamma 0.2
      --sophia_lr "${sophia_lr}"
      --sophia_lr_schedule constant
      --weight_decay 0.0001
      --image_size 224
      --beta1 0.9
      --beta2 0.95
      --epsilon 1e-8
      --rho 0.003
      --tau 10
      --coverage_threshold 0.6
      --first_score_round 2
      --score_interval 10
      --min_k "${min_k}"
      --max_k "${max_k}"
      --selection_strategy dynamic
      --k_strategy dynamic
      --fixed_k 3
      --fixed_layers ""
      --hybrid_hessian_scope "$scope"
      --hybrid_hessian_estimates 1
      --hybrid_track_m_for_all_layers true
      --hybrid_warmup_hessian_round1 "$warmup"
      --print_every_round true
      --save_csv true
      --output_dir "${output_dir}"
      --device cuda:0
      --grouping_mode 8groups
      --num_workers 2
      --target_accuracy "${target_accuracy}"
  )
  if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf '%q ' python -u main.py "${args[@]}"
    printf '\n'
    return
  fi
  mkdir "$output_dir"
  echo "Running $name scope=$scope warmup=$warmup"
  python -u main.py "${args[@]}" 2>&1 | tee "$logs/${name}_live.log"
  local report="$output_dir/${name}_flops.log"
  test -s "$report"
  grep -q '^ΔTime (FS - DynaHybrid)' "$report"
  cp "$report" "$logs/${name}_flops.log"
  for algo in fedavg fedprox fedsophia dynahybrid_sophia; do
    test -s "$output_dir/${algo}_compute_summary.csv"
    cat "$output_dir/${algo}_compute_summary.csv" >> "$logs/${name}_live.log"
  done
}

for seed in 42 43 44; do
    run_table2 mnist alexnet "${seed}" 60000 0.10 0.001 constant 0.05 2 4 0.98
    run_table2 cifar10 alexnet "${seed}" 50000 0.05 0.01 constant 0.01 2 4 0.84
    run_table2 cifar100 alexnet "${seed}" 50000 0.10 0.001 constant 0.01 2 4 0.50
    run_table2 mnist resnet18 "${seed}" 60000 0.10 0.01 constant 0.05 1 3 0.98
    run_table2 cifar10 resnet18 "${seed}" 50000 0.05 0.01 multistep 0.05 1 3 0.84
    run_table2 cifar100 resnet18 "${seed}" 50000 0.10 0.001 multistep 0.05 1 3 0.50
    run_table2 mnist googlenet "${seed}" 60000 0.10 0.001 constant 0.01 1 3 0.98
    run_table2 cifar10 googlenet "${seed}" 50000 0.05 0.01 multistep 0.05 1 3 0.84
    run_table2 cifar100 googlenet "${seed}" 50000 0.05 0.001 multistep 0.05 1 3 0.60
done
echo "Processed 27 configurations."

```
