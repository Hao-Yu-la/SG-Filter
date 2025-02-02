
python test_evaluate_performance.py \
  --config_file config/financial_config.ini \
  --func evaluate_answer_other \
  --retrieval_result_path ../other/knowledge_graph_result/financialqa_test_32b_7000_1.22.json \
  --answer_result_path ../other/knowledge_graph_result/financialqa_test_32b_answer_1.22.json \
  --evaluation_result_path ../output/evaluation/financial/evaluation_knowledge_graph_1.22.json