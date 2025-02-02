
python test_retrieval.py \
  --config config/scifact_config.ini \
  --filter_method search_after_filter \
  --use_hnsw \
  --ef 100 \
  --disable_log \
  # --use_query_rewrite \
