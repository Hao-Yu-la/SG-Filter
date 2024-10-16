import logging
import time
import os

def init_logging(log_path):
  logger = logging.getLogger('my_logger')
  logger.setLevel(logging.DEBUG)
  time_str = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
  if not os.path.exists(log_path):
    os.makedirs(log_path)
  file_handler = logging.FileHandler(log_path + time_str + '.log')
  file_handler.setLevel(logging.DEBUG)
  stream_handler = logging.StreamHandler()
  formatter = logging.Formatter('%(levelname)s - %(message)s')
  file_handler.setFormatter(formatter)
  stream_handler.setFormatter(formatter)
  logger.addHandler(file_handler)
  logger.addHandler(stream_handler)