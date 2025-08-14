# Copyright 2021 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
import json
import time
from langchain_community.chat_models import AzureChatOpenAI
from langchain.schema import HumanMessage

logger = logging.getLogger('my_logger')

class AnswerGenerator:
  '''
  AnswerGenerator is a class that generates the answer to the question based on retrieval results.
  '''
  def __init__(self, model_name, api_key, api_base, api_version, output_filename="", max_retries=5, retry_delay=3):
    self.model_name = model_name
    self.api_key = api_key
    self.api_base = api_base
    self.api_version = api_version
    self.model = AzureChatOpenAI(
      openai_api_base=self.api_base,
      openai_api_version=self.api_version,
      deployment_name=self.model_name,
      openai_api_key=self.api_key,
      openai_api_type="azure",
      max_tokens=4096,
      temperature=0
    )
    self.output_filename = output_filename
    self.max_retries = max_retries
    self.retry_delay = retry_delay
    if self.output_filename:
      if not os.path.exists(os.path.dirname(self.output_filename)):
        os.makedirs(os.path.dirname(self.output_filename))

  def answer(self, question, related_collections: list[str]):
    '''
    answer is a method that generates the answer to the question based on retrieval results.
    '''
    related_collections_str = ""
    for collection in related_collections:
      related_collections_str += collection + "\n"
    answer_prompt = f'''
      You are a reading comprehension expert with excellent paper reading and question answer skills, good at text reading, text understanding, and can answer relevant questions based on supplementary text. Below the user will provide you with the question and the relevant texts. You need to carefully read the relevant text, carefully think about the answer to the question. Please provide an accurate, concise and comprehensive answer. Please answer the question in strict accordance with the relevant text given, and do not add information to the answer that is not in the relevant text.
      Please answer the question according to the relevant text below:
      question: {question}
      relevant text: [
        {related_collections_str}
      ]
    '''
    # You are an excellent researcher in the field of natural language processing, with excellent paper reading and question and answer skills. Below the user will provide you with the question and the relevant texts. You need to carefully read the relevant text and think about the answer to the question. Please provide a detailed and comprehensive answer.
    # As an accomplished researcher in natural language processing, you possess outstanding abilities in scholarly literature analysis and refined Q&A skills. The user will present a question and supplementary texts. Carefully scrutinize the associated text and contemplate the queried information. Your response should be thorough and comprehensive.

    retry_count = 0
    while retry_count < self.max_retries:
      try:
        response = self.model([HumanMessage(content=answer_prompt)])
        output = response.content
        if self.output_filename:
          with open(self.output_filename, "a") as f:
            json.dump({"question": question, "related_collections": related_collections, "answer": output}, f, ensure_ascii=False)
            f.write("\n")
        return output
      except Exception as e:
        logger.error(f"Error in answer when try {retry_count}: {e}")
        retry_count += 1
        time.sleep(self.retry_delay)
    return ""

class AnswerEvaluator:
  def __init__(self, model_name, api_key, api_base, api_version, output_filename="", max_retries=5, retry_delay=3):
    self.model_name = model_name
    self.api_key = api_key
    self.api_base = api_base
    self.api_version = api_version
    self.model = AzureChatOpenAI(
      openai_api_base=self.api_base,
      openai_api_version=self.api_version,
      deployment_name=self.model_name,
      openai_api_key=self.api_key,
      openai_api_type="azure",
      max_tokens=2048,
      temperature=0
    )
    self.output_filename = output_filename
    self.max_retries = max_retries
    self.retry_delay = retry_delay
    if self.output_filename:
      if not os.path.exists(os.path.dirname(self.output_filename)):
        os.makedirs(os.path.dirname(self.output_filename))
    self.eval_prompt = f'''
      You are an expert professor specialized in grading whether the answer provided by the user to the question is correct or not according to the standard answer and related fact. The user will provide you with the following information: 
      1. The question 
      2. The standard answer 
      3. The fact about the question
      4. The answer provided by user
      You should carefully read and analyze the answer provided by user and compare it with the standard answer, determine whether the user's answer is correct or false, and provide a detailed assessment and rationale, explaining your judgment. When the user's answer matches the standard answer can it be judged to be correct, otherwise it is wrong. If the answer contains correct information, but has some redundant information, it can also be judged to be correct. Please provide the assessment in a standardized format: 
      [Assessment]: Correct/False
      [Reasoning]: Provide detailed reasoning for the assessment.
      
      ######################
      -Examples-
      ######################
      Example 1:
      Question: What is the dataset used in the "Cross-lingual Pre-training Based Transfer for Zero-shot Neural Machine Translation" paper?
      Standard answer: Europarl and MultiUN.
      Facts about the question: We evaluate our cross-lingual pre-training based transfer approach against several strong baselines on two public datatsets, Europarl BIBREF31 and MultiUN BIBREF32, which contain multi-parallel evaluation data to assess the zero-shot performance. 
      User answer: Europarl and MultiUN
      ######################
      Output:
      [Assessment]: Correct
      [Reasoning]: The user's answer is correct, "Cross-lingual Pre-training Based Transfer for Zero-shot Neural Machine Translation" paper used Europarl and MultiUN in the experiments.
      
      ######################
      Example 2:
      Question: What is the capital of France?
      Standard answer: Paris
      Facts about the question: The capital of France is Paris.
      User answer: London
      ######################
      Output:
      [Assessment]: False
      [Reasoning]: The user's answer is false, the capital of France is Paris, not London.
      
      ######################
      Example 3:
      Question: Are both Cynthia Mort and George Archainbaud American?
      Standard answer: yes
      Facts about the question: Cynthia Mort is American. George Archainbaud is American.
      User answer: I'm not familiar with specific individuals named Cynthia Mort and George Archainbaud, it's difficult to provide a definite answer.
      ######################
      Output:
      [Assessment]: False
      [Reasoning]: The user's answer did not give the correct answer.
    '''

  def evaluate(self, question, standard_answer, facts: list[str], answer):
    '''
    evaluate is a method that evaluates the answer to the question based on the standard answer.
    '''
    facts_str = ""
    for fact in facts:
      facts_str += fact + " "
    input = self.eval_prompt + f'''

    ######################
    -Real Data-
    ######################
    Question: {question}
    Standard answer: {standard_answer}
    Facts about the question: {facts_str}
    User answer: {answer}
    ######################
    Output:
    '''

    retry_count = 0
    while retry_count < self.max_retries:
      try:
        response = self.model([HumanMessage(content=input)])
        output = response.content
        if "[Assessment]: Correct" in output:
          if self.output_filename:
            with open(self.output_filename, "a") as f:
              json.dump({"question": question, "standard_answer": standard_answer, "facts": facts, "answer": answer, "evaluation": output, "judgement": True}, f, ensure_ascii=False)
              f.write("\n")
          return True, output
        elif "[Assessment]: False" in output:
          if self.output_filename:
            with open(self.output_filename, "a") as f:
              json.dump({"question": question, "standard_answer": standard_answer, "facts": facts, "answer": answer, "evaluation": output, "judgement": False}, f, ensure_ascii=False)
              f.write("\n")
          return False, output
        else:
          raise Exception(f"The assessment is not in Correct/False: {output}")
      except Exception as e:
        logger.error(f"Error in evaluate when try {retry_count}: {e}")
        retry_count += 1
        time.sleep(self.retry_delay)
    return None, ""
