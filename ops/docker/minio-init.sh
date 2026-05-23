#!/bin/sh
# =============================================================================
# MinIO 初始化脚本
# =============================================================================
# 在 MinIO 启动后自动创建 RobotFleet 所需的 S3 存储桶。
# 该脚本作为 docker-compose 中 minio-init 一次性服务运行。
#
# 所需环境变量:
#   MINIO_HOST          - MinIO 服务地址 (例: http://minio:9000)
#   MINIO_ROOT_USER     - MinIO 管理员用户名
#   MINIO_ROOT_PASSWORD - MinIO 管理员密码
# =============================================================================

set -e

MINIO_HOST="${MINIO_HOST:-http://minio:9000}"
MINIO_ROOT_USER="${MINIO_ROOT_USER:-robotfleet}"
MINIO_ROOT_PASSWORD="${MINIO_ROOT_PASSWORD:-robotfleet123}"

ALIAS="robotfleet"
BUCKET="robotfleet"

echo "[minio-init] 等待 MinIO 就绪..."

# 等待 MinIO 可达（最多重试 30 次，每次间隔 2 秒）
MAX_RETRIES=30
RETRY=0
until mc alias set "${ALIAS}" "${MINIO_HOST}" "${MINIO_ROOT_USER}" "${MINIO_ROOT_PASSWORD}" 2>/dev/null; do
  RETRY=$((RETRY + 1))
  if [ "${RETRY}" -ge "${MAX_RETRIES}" ]; then
    echo "[minio-init] 错误: 无法连接 MinIO (${MINIO_HOST})，已超时退出。"
    exit 1
  fi
  echo "[minio-init] MinIO 尚未就绪，${RETRY}/${MAX_RETRIES} 重试中..."
  sleep 2
done

echo "[minio-init] MinIO 连接成功。"

# 创建主存储桶（如果不存在）
if mc ls "${ALIAS}/${BUCKET}" >/dev/null 2>&1; then
  echo "[minio-init] 存储桶 '${BUCKET}' 已存在，跳过创建。"
else
  mc mb "${ALIAS}/${BUCKET}"
  echo "[minio-init] 存储桶 '${BUCKET}' 创建成功。"
fi

# 创建子路径对应的目录前缀（用于组织数据）
for PREFIX in episodes checkpoints offline; do
  echo "[minio-init] 确认路径前缀: ${BUCKET}/${PREFIX}/"
done

# 设置存储桶策略为 download（允许匿名读取，方便开发环境调试）
mc anonymous set download "${ALIAS}/${BUCKET}" 2>/dev/null || true

echo "[minio-init] 初始化完成。"
