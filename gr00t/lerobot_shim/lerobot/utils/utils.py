import logging


def init_logging(*_, **__):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
