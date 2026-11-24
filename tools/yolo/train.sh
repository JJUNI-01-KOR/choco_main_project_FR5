#!/usr/bin/env bash
# YOLO-OBB 글자 검출기 학습 (cube_word_v4 에서 쓴 설정)
# 사용: ./train.sh [이름] [시작 가중치] [data.yaml 경로]
#   예: ./train.sh cube_word_v5 runs/obb/cube_word_v4/weights/best.pt
# 환경: ~/yolo_env (Python 3.10) 활성화, ultralytics 8.4.216 에서 학습함
set -euo pipefail

NAME="${1:-cube_word_v4}"
MODEL="${2:-yolov8n-obb.pt}"
DATA="${3:-$HOME/cube_dataset/dataset/data.yaml}"

# 글자 방향(밑줄)이 의미를 가지므로 좌우·상하 뒤집기는 끈다. 큐브는 어느 각도로든 놓이므로 degrees=180.
yolo obb train \
  model="$MODEL" data="$DATA" name="$NAME" \
  epochs=80 patience=30 batch=4 imgsz=1280 \
  fliplr=0 flipud=0 degrees=180
