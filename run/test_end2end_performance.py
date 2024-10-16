import sys
sys.path.append("..")
import utils
import gfilter
import logging
import configparser
import os
import json
from tqdm import tqdm

# Load config
config_file = sys.argv[1]
config = configparser.ConfigParser()
config.read(config_file)
utils.log.init_logging(config['log']['log_path'])
logger = logging.getLogger('my_logger')

# Load dataset
dataset_path = config.get('dataset', 'dataset_path')
dataset_name = config.get('dataset', 'dataset_name')
logger.info(f"Loading dataset {dataset_name} from {dataset_path}")
dataset_loader = gfilter.data_preprocessing.DatasetLoader(dataset_path, dataset_name)
logger.info(f"Loaded dataset {dataset_name} collections from {dataset_name}")


def generate_answer(retrieval_result_path, output_filename):
  answer_generator = utils.evaluation.AnswerGenerator(
    config.get('answer_generator', 'model_name'), 
    config.get('answer_generator', 'api_key'), 
    config.get('answer_generator', 'api_base'), 
    config.get('answer_generator', 'api_version'), 
    output_filename=output_filename)
  # Load retrieval results
  with open(retrieval_result_path, 'r') as f:
    retrieval_results = [json.loads(line) for line in f]
  logger.info(f"Loaded {len(retrieval_results)} retrieval results from {retrieval_result_path}")
  logger.info(f"Generating answers for {len(retrieval_results)} questions")
  for i in tqdm(range(config.getint('retrieval', 'question_num'))):
    question = dataset_loader.dataset.qas[i]["question"]
    related_collections = retrieval_results[i]["collection_content"]
    answer = answer_generator.answer(question, related_collections)
    retrieval_results[i]["answer"] = answer
  logger.info(f"Generated answers for {len(retrieval_results)} questions")

def evaluate_answer(answer_result_path, output_filename):
  answer_evaluator = utils.evaluation.AnswerEvaluator(
    config.get('answer_evaluator', 'model_name'), 
    config.get('answer_evaluator', 'api_key'), 
    config.get('answer_evaluator', 'api_base'), 
    config.get('answer_evaluator', 'api_version'), 
    output_filename=output_filename)
  # Load answer results
  logger.info(f"Loading answer results from {answer_result_path}")
  with open(answer_result_path, 'r') as f:
    answer_results = [json.loads(line) for line in f]
  logger.info(f"Loaded {len(answer_results)} answer results from {answer_result_path}")
  logger.info(f"Evaluating answers for {len(answer_results)} questions")
  correct_count = 0
  false_count = 0
  invalid_question_num = 0
  for i in tqdm(range(config.getint('retrieval', 'question_num'))):
    question = answer_results[i]["question"]
    answer = answer_results[i]["answer"]
    if question != dataset_loader.dataset.qas[i]["question"]:
      logger.error(f"Question {i} does not match")
    if dataset_name == "qasper":
      if len(dataset_loader.dataset.qas[i]["highlight_evidence"]) == 0:
        invalid_question_num += 1
        continue
      facts = dataset_loader.dataset.qas[i]["highlight_evidence"]
    elif dataset_name == "financial":
      facts = dataset_loader.dataset.qas[i]["evidence"]
    else:
      raise ValueError(f"Dataset {dataset_name} not supported")
    standard_answer = dataset_loader.dataset.qas[i]["answer"]
    judgement, output = answer_evaluator.evaluate(question, standard_answer, facts, answer)
    if judgement == True:
      correct_count += 1
    elif judgement == False:
      false_count += 1
    else:
      invalid_question_num += 1
    answer_results[i]["judgement"] = judgement
    answer_results[i]["output"] = output
  logger.info(f"Evaluated answers for {len(answer_results)} questions")
  logger.info(f"Correct count: {correct_count}, False count: {false_count}, Invalid question num: {invalid_question_num}")
  logger.info(f"Accuracy: {correct_count / (correct_count + false_count)}")
  return correct_count / (correct_count + false_count)

def generate_answer_other(retrieval_result_path, output_filename):
  answer_generator = utils.evaluation.AnswerGenerator(
    config.get('answer_generator', 'model_name'), 
    config.get('answer_generator', 'api_key'), 
    config.get('answer_generator', 'api_base'), 
    config.get('answer_generator', 'api_version'), 
    output_filename=output_filename)
  # Load retrieval results
  with open(retrieval_result_path, 'r') as f:
    retrieval_results = json.load(f)
  logger.info(f"Loaded {len(retrieval_results)} retrieval results from {retrieval_result_path}")
  logger.info(f"Generating answers for {len(retrieval_results)} questions")
  for question, value in tqdm(retrieval_results.items()):
    related_collections = value["related_collections"]
    answer = answer_generator.answer(question, related_collections)
    retrieval_results[question]["answer"] = answer
  logger.info(f"Generated answers for {len(retrieval_results)} questions")
  return retrieval_results

def evaluate_answer_other(retrieval_result_path, answer_result_path, output_filename):
  answer_evaluator = utils.evaluation.AnswerEvaluator(
    config.get('answer_evaluator', 'model_name'), 
    config.get('answer_evaluator', 'api_key'), 
    config.get('answer_evaluator', 'api_base'), 
    config.get('answer_evaluator', 'api_version'), 
    output_filename=output_filename)
  # Load retrieval results
  with open(retrieval_result_path, 'r') as f:
    retrieval_results = json.load(f)
  logger.info(f"Loaded {len(retrieval_results)} retrieval results from {retrieval_result_path}")
  standard_answers = []
  facts = []
  for key, value in retrieval_results.items():
    standard_answers.append(value["standard_answer"])
    facts.append(value["evidence"])
  # Load answer results
  with open(answer_result_path, 'r') as f:
    answer_results = [json.loads(line) for line in f]
  logger.info(f"Loaded {len(answer_results)} answer results from {answer_result_path}")
  logger.info(f"Evaluating answers for {len(answer_results)} questions")
  correct_count = 0
  false_count = 0
  invalid_question_num = 0
  for i in tqdm(range(len(answer_results))):
    question = answer_results[i]["question"]
    answer = answer_results[i]["answer"]
    standard_answer = standard_answers[i]
    if dataset_name == "qasper":
      if len(facts[i]) == 0:
        invalid_question_num += 1
        continue
      fact = facts[i]
    elif dataset_name == "financial":
      fact = facts[i]
    else:
      raise ValueError(f"Dataset {dataset_name} not supported")
    judgement, output = answer_evaluator.evaluate(question, standard_answer, fact, answer)
    if judgement == True:
      correct_count += 1
    elif judgement == False:
      false_count += 1
    else:
      invalid_question_num += 1
    answer_results[i]["judgement"] = judgement
    answer_results[i]["output"] = output
  logger.info(f"Evaluated answers for {len(answer_results)} questions")
  logger.info(f"Correct count: {correct_count}, False count: {false_count}, Invalid question num: {invalid_question_num}")
  logger.info(f"Accuracy: {correct_count / (correct_count + false_count)}")
  return correct_count / (correct_count + false_count)

if __name__ == "__main__":
  generate_answer(sys.argv[2], sys.argv[3])
  # evaluate_answer(sys.argv[2], sys.argv[3])
  # generate_answer_other(sys.argv[2], sys.argv[3])
  # evaluate_answer_other(sys.argv[2], sys.argv[3], sys.argv[4])
