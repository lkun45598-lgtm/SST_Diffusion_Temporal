#!/usr/bin/env bash
# 顺序构建三源全量缓存：LLC(快) -> MUR -> JAXA(最久)。
# 单进程数默认 6；NFS 读瓶颈，别开太多。
set -u
cd "$(dirname "$0")/.." || exit 1
export LD_LIBRARY_PATH=/home/lz/miniconda3/lib:${LD_LIBRARY_PATH:-}
PY=/home/lz/miniconda3/envs/pytorch/bin/python
W=${W:-6}
mkdir -p outputs/reports/cache_logs

for s in llc mur jaxa; do
  echo "===== $(date '+%F %T') start $s ====="
  $PY scripts/build_cache.py --source "$s" --workers "$W" 2>&1 | tee "outputs/reports/cache_logs/$s.log"
  echo "===== $(date '+%F %T') done $s (exit ${PIPESTATUS[0]}) ====="
done
echo "===== $(date '+%F %T') ALL DONE ====="
