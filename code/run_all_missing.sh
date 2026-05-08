#!/bin/bash
# run_all_missing.sh
# Trains all remaining ResNet experiments (depth 20, 56, 110) sequentially.
# Safe to re-run after a reboot – it skips already completed jobs.

set -e   # stop on unexpected errors

PROJECT_DIR="/Users/aminahsoueidan/Desktop/resnet-ablation"
cd "$PROJECT_DIR"
source venv/bin/activate
cd code

REQUIRED_EPOCHS=164
SEED=42

check_done() {
    # Returns 0 (true) if the given run already has a full log.json
    local depth=$1
    local block=$2
    local run="resnet${depth}_${block}_seed${SEED}"
    local log_path="../results/${run}/log.json"

    if [ -f "$log_path" ]; then
        epochs=$(python3 -c "import json; print(len(json.load(open('$log_path'))['train_loss']))" 2>/dev/null)
        if [ "$epochs" = "$REQUIRED_EPOCHS" ]; then
            return 0
        fi
    fi
    return 1
}

train_one() {
    local depth=$1
    local block=$2
    echo ""
    echo "============================================================"
    echo "▶️  Training ResNet-$depth $block (seed=$SEED, epochs=$REQUIRED_EPOCHS)"
    echo "============================================================"
    caffeinate -i python train.py --depth "$depth" --block "$block" --seed "$SEED"
    if [ $? -ne 0 ]; then
        echo "❌ Training failed for ResNet-$depth $block – aborting script."
        exit 1
    fi
    echo "✅ ResNet-$depth $block finished."
}

# Depth 20 (all blocks)
for block in plain identity projection concat; do
    if check_done 20 "$block"; then
        echo "✅ ResNet-20 $block already completed – skipping."
    else
        train_one 20 "$block"
    fi
done

# Depth 56 (all blocks)
for block in plain identity projection concat; do
    if check_done 56 "$block"; then
        echo "✅ ResNet-56 $block already completed – skipping."
    else
        train_one 56 "$block"
    fi
done

# Depth 110 (all blocks)
for block in plain identity projection concat; do
    if check_done 110 "$block"; then
        echo "✅ ResNet-110 $block already completed – skipping."
    else
        train_one 110 "$block"
    fi
done

echo ""
echo "🏁 All experiments are done! Run 'python gradient_analysis.py --all-depths' to see results."