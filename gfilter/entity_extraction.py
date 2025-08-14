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
import re
import time
import json
import os
from langchain_community.chat_models import AzureChatOpenAI
from langchain.schema import HumanMessage

logger = logging.getLogger('my_logger')

class EntityExtractor:
  '''
  EntityExtractor is a class that extracts entities from a given text.
  It uses the LangChain library to interact with the OpenAI API.
  '''
  def __init__(self, model_name, api_key, api_base, api_version, entity_types, output_filename="", record_delimiter="**", completion_delimite="*end*", max_retries=5, retry_delay=3):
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
    self.entity_types = entity_types
    self.output_filename = output_filename
    self.record_delimiter = record_delimiter
    self.completion_delimiter = completion_delimite
    self.max_retries = max_retries
    self.retry_delay = retry_delay
    if self.output_filename:
      if not os.path.exists(os.path.dirname(self.output_filename)):
        os.makedirs(os.path.dirname(self.output_filename))

    self.GRAPH_EXTRACTION_PROMPT = f"""
    -Goal-
    Given a text document that is potentially relevant to this activity and a list of entity types, identify all entities of those types from the text and give only one SUMMARY entity to  summarize the meaning of this text. 

    -Steps-
    1. Identify all entities. For each identified entity, extract the following information:
    - entity_name: Name of the entity, capitalized
    - entity_type: One of the following types: [{self.entity_types}]
    Format each entity as ("entity_name":<entity_name> "entity_type":<entity_type>)
    
    2. From the entities identified in step 1, identify all pairs of (source_entity, target_entity) that are *clearly related* to each other.
    For each pair of related entities, extract the following information:
    - source_entity: name of the source entity, as identified in step 1
    - target_entity: name of the target entity, as identified in step 1
    - relationship_description: explanation as to why you think the source entity and the target entity are related to each other
    - relationship_strength: a numeric score between 1-10 indicating strength of the relationship between the source entity and target entity
    Format each relationship as ("source_entity":<source_entity> "target_entity":<target_entity> "relationship_description":<relationship_description> "relationship_strength":<relationship_strength>)
    
    3. Return output in English as a single list of all the entities and relationships identified in steps 1 and 2. Use **{self.record_delimiter}** as the list delimiter.
    
    4. When finished, output {self.completion_delimiter}
    
    ######################
    -Examples-
    ######################
    Example 1:
    Entity_types: SUMMARY,ORGANIZATION,PERSON
    Text:
    The Verdantis's Central Institution is scheduled to meet on Monday and Thursday, with the institution planning to release its latest policy decision on Thursday at 1:30 p.m. PDT, followed by a press conference where Central Institution Chair Martin Smith will take questions. Investors expect the Market Strategy Committee to hold its benchmark interest rate steady in a range of 3.5%-3.75%.
    ######################
    Output:
    ("entity_name":policy decision "entity_type":SUMMARY)
    {self.record_delimiter}
    ("entity_name":Central Institution "entity_type":ORGANIZATION)
    {self.record_delimiter}
    ("entity_name":Martin Smith "entity_type":PERSON)
    {self.record_delimiter}
    ("entity_name":Market Strategy Committee "entity_type":ORGANIZATION)
    {self.record_delimiter}
    ("source_entity":Martin Smith "target_entity":Central Institution "relationship_description":Martin Smith is the Chair of the Central Institution and will answer questions at a press conference "relationship_strength":9)
    {self.completion_delimiter}

    ######################
    Example 2:
    Entity_types: SUMMARY,ORGANIZATION
    Text:
    TechGlobal's (TG) stock skyrocketed in its opening day on the Global Exchange Thursday. But IPO experts warn that the semiconductor corporation's debut on the public markets isn't indicative of how other newly listed companies may perform.

    TechGlobal, a formerly public company, was taken private by Vision Holdings in 2014. The well-established chip designer says it powers 85% of premium smartphones.
    ######################
    Output:
    ("entity_name":TechGlobal's IPO "entity_type":SUMMARY)
    {self.record_delimiter}
    ("entity_name":TechGlobal(TG) "entity_type":ORGANIZATION)
    {self.record_delimiter}
    ("entity_name":Vision Holdings "entity_type":ORGANIZATION)
    {self.record_delimiter}
    ("source_entity":TechGlobal "target_entity":Vision Holdings "relationship_description":Vision Holdings formerly owned TechGlobal from 2014 until present "relationship_strength":5)
    {self.completion_delimiter}
    ######################
    Example 3:
    Entity_types: SUMMARY,ORGANIZATION,GEO,PERSON
    Text:
    Five Aurelians jailed for 8 years in Firuzabad and widely regarded as hostages are on their way home to Aurelia.

    The swap orchestrated by Quintara was finalized when $8bn of Firuzi funds were transferred to financial institutions in Krohaara, the capital of Quintara.

    The exchange initiated in Firuzabad's capital, Tiruzia, led to the four men and one woman, who are also Firuzi nationals, boarding a chartered flight to Krohaara.

    They were welcomed by senior Aurelian officials and are now on their way to Aurelia's capital, Cashion.

    The Aurelians include 39-year-old businessman Samuel Namara, who has been held in Tiruzia's Alhamia Prison, as well as journalist Durke Bataglani, 59, and environmentalist Meggie Tazbah, 53, who also holds Bratinas nationality.
    ######################
    Output:
    ("entity_name":Exchange of hostages and funds "entity_type":SUMMARY)
    {self.record_delimiter}
    ("entity_name":Firuzabad "entity_type":GEO)
    {self.record_delimiter}
    ("entity_name":Aurelia "entity_type":GEO)
    {self.record_delimiter}
    ("entity_name":Quintara "entity_type":GEO)
    {self.record_delimiter}
    ("entity_name":Tiruzia "entity_type":GEO)
    {self.record_delimiter}
    ("entity_name":Krohaara "entity_type":GEO)
    {self.record_delimiter}
    ("entity_name":Cashion "entity_type":GEO)
    {self.record_delimiter}
    ("entity_name":Samuel Namara "entity_type":PERSON)
    {self.record_delimiter}
    ("entity_name":Alhamia Prison "entity_type":GEO)
    {self.record_delimiter}
    ("entity_name":Durke Bataglani "entity_type":PERSON)
    {self.record_delimiter}
    ("entity_name":Meggie Tazbah "entity_type":PERSON)
    {self.record_delimiter}
    ("source_entity":Firuzabad "target_entity":Aurelia "relationship_description":Firuzabad negotiated a hostage exchange with Aurelia "relationship_strength":2)
    {self.record_delimiter}
    ("source_entity":Quintara "target_entity":Aurelia "relationship_description":Quintara brokered the hostage exchange between Firuzabad and Aurelia "relationship_strength":2)
    {self.record_delimiter}
    ("source_entity":Quintara "target_entity":Firuzabad "relationship_description":Quintara brokered the hostage exchange between Firuzabad and Aurelia "relationship_strength":2)
    {self.record_delimiter}
    ("source_entity":Samuel Namara "target_entity":Alhamia Prison "relationship_description":Samuel Namara was a prisoner at Alhamia prison "relationship_strength":8)
    {self.record_delimiter}
    ("source_entity":Samuel Namara "target_entity":Meggie Tazbah "relationship_description":Samuel Namara and Meggie Tazbah were exchanged in the same hostage release "relationship_strength":2)
    {self.record_delimiter}
    ("source_entity":Samuel Namara "target_entity":Durke Bataglani "relationship_description":Samuel Namara and Durke Bataglani were exchanged in the same hostage release "relationship_strength":2)
    {self.record_delimiter}
    ("source_entity":Meggie Tazbah "target_entity":Durke Bataglani "relationship_description":Meggie Tazbah and Durke Bataglani were exchanged in the same hostage release "relationship_strength":2)
    {self.record_delimiter}
    ("source_entity":Samuel Namara "target_entity":Firuzabad "relationship_description":Samuel Namara was a hostage in Firuzabad "relationship_strength":2)
    {self.record_delimiter}
    ("source_entity":Meggie Tazbah "target_entity":Firuzabad "relationship_description":Meggie Tazbah was a hostage in Firuzabad "relationship_strength":2)
    {self.record_delimiter}
    ("source_entity":Durke Bataglani "target_entity":Firuzabad "relationship_description":Durke Bataglani was a hostage in Firuzabad "relationship_strength":2)
    {self.completion_delimiter}

    ######################
    Example 4:
    Entity_types: SUMMARY,COMPANY,PRODUCT,TECHNOLOGY,DATE
    Text:
    Some of the most recent applications of GPU-powered deep learning include recommendation systems, which are AI algorithms trained to understand the preferences, previous decisions, and characteristics of people and products using data gathered about their interactions, large language models, which can recognize, summarize, translate, predict and generate text and other content based on knowledge gained from massive datasets, and generative AI, which uses algorithms that create new content, including audio, code, images, text, simulations, and videos, based on the data they have been trained on.
    ######################
    Output:
    ("entity_name":recent applications of GPU-powered deep learning "entity_type":SUMMARY)
    {self.record_delimiter}
    ("entity_name":GPU-powered deep learning "entity_type":TECHNOLOGY)
    {self.record_delimiter}
    ("entity_name":Recommendation systems "entity_type":TECHNOLOGY)
    {self.record_delimiter}
    ("entity_name":Large language models "entity_type":TECHNOLOGY)
    {self.record_delimiter}
    ("entity_name":Generative AI "entity_type":TECHNOLOGY)
    {self.record_delimiter}
    ("source_entity":GPU-powered deep learning "target_entity":Recommendation systems "relationship_description":Recommendation systems are one of the applications of GPU-powered deep learning "relationship_strength":8)
    {self.record_delimiter}
    ("source_entity":GPU-powered deep learning "target_entity":Large language models "relationship_description":Large language models are one of the applications of GPU-powered deep learning "relationship_strength":8)
    {self.record_delimiter}
    ("source_entity":GPU-powered deep learning "target_entity":Generative AI "relationship_description":Generative AI is one of the applications of GPU-powered deep learning "relationship_strength":8)
    {self.record_delimiter}
    ("source_entity":Recommendation systems "target_entity":Large language models "relationship_description":Both recommendation systems and large language models are applications of GPU-powered deep learning "relationship_strength":6)
    {self.record_delimiter}
    ("source_entity":Recommendation systems "target_entity":Generative AI "relationship_description":Both recommendation systems and generative AI are applications of GPU-powered deep learning "relationship_strength":6)
    {self.record_delimiter}
    ("source_entity":Large language models "target_entity":Generative AI "relationship_description":Both large language models and generative AI are applications of GPU-powered deep learning "relationship_strength":6)
    {self.completion_delimiter}
    """
    logger.info(f"Init entity extraction model {self.model_name}.")

  def extract_entities(self, text: str):
    input = self.GRAPH_EXTRACTION_PROMPT + f"""

    ######################
    -Real Data-
    ######################
    Entity_types: {self.entity_types}
    Text: {text}
    ######################
    Output:
    """
    
    retry_count = 0
    while retry_count < self.max_retries:
      try:
        response = self.model([HumanMessage(content=input)])
        output = response.content
        entity_names = re.findall(r'"entity_name":(.*?) "entity_type"', output)
        entity_types = re.findall(r'"entity_type":(\w+)', output)
        source_entities = re.findall(r'"source_entity":([^"]+)', output)
        target_entities = re.findall(r'"target_entity":([^"]+)', output)
        relationship_descriptions = re.findall(r'"relationship_description":([^"]+)', output)
        relationship_strengths = re.findall(r'"relationship_strength":(\w+)', output)
        if len(entity_names) != len(entity_types):
          raise ValueError("entity_names and entity_types have different lengths, output: {}".format(output))
        for entity_name, entity_type in zip(entity_names, entity_types):
          if entity_type not in self.entity_types:
            # raise ValueError("entity_type {} not in entity_types {}".format(entity_type, self.entity_types))
            logger.error("entity {} entity_type {} not in entity_types {}".format(entity_name, entity_type, self.entity_types))
        if self.output_filename:
          with open(self.output_filename, 'a') as f:
            json.dump({"text": text, "entity_names": entity_names, "entity_types": entity_types, "source_entities": source_entities, "target_entities": target_entities, "relationship_descriptions": relationship_descriptions, "relationship_strengths": relationship_strengths}, f, ensure_ascii=False)
            f.write("\n")
        return entity_names, entity_types, source_entities, target_entities, relationship_descriptions, relationship_strengths
      except Exception as e:
        logger.error(f"Error in extract_entities when try {retry_count}: {e}")
        retry_count += 1
        time.sleep(self.retry_delay)
    return [], [], [], [], [], []
  
if __name__ == "__main__":
  import configparser
  config = configparser.ConfigParser()
  config.read('../config.ini')
  model_name = config.get('entity_extractor', 'model_name')
  api_key = config.get('entity_extractor', 'api_key')
  api_base = config.get('entity_extractor', 'api_base')
  api_version = config.get('entity_extractor', 'api_version')
  entity_types = config.get('entity_extractor', 'entity_types')
  entity_extractor = EntityExtractor(model_name, api_key, api_base, api_version, entity_types)
  text = "Transfer learning between different language pairs has shown its effectiveness for Neural Machine Translation (NMT) in low-resource scenario. However, existing transfer methods involving a common target language are far from success in the extreme scenario of zero-shot translation, due to the language space mismatch problem between transferor (the parent model) and transferee (the child model) on the source side. To address this challenge, we propose an effective transfer learning approach based on cross-lingual pre-training. Our key idea is to make all source languages share the same feature space and thus enable a smooth transition for zero-shot translation. To this end, we introduce one monolingual pre-training method and two bilingual pre-training methods to obtain a universal encoder for different languages. Once the universal encoder is constructed, the parent model built on such encoder is trained with large-scale annotated data and then directly applied in zero-shot translation scenario. Experiments on two public datasets show that our approach significantly outperforms strong pivot-based baseline and various multilingual NMT approaches."
  entity_names, entity_types, source_entities, target_entities, relationship_descriptions, relationship_strengths = entity_extractor.extract_entities(text)
  print(entity_names)
  print(entity_types)
  print(source_entities)
  print(target_entities)
  print(relationship_descriptions)
  print(relationship_strengths)

