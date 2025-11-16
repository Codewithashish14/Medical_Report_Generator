#!/usr/bin/env bash
set -e
python src/generate_synthetic_xray.py --out_dir data --train_samples 200 --val_samples 80 --img_size 224
python src/train.py --data_dir data --img_size 224 --epochs 3 --batch_size 16 --model_dir models
echo "Trained model saved to models/xray_model.h5 (if training completed)"
echo "Start the app with: python src/app.py --model_path models/xray_model.h5 --port 5000"