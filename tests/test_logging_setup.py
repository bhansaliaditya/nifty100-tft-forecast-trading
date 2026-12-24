import logging

from trading.logging_setup import setup_logging


def test_writes_ist_timestamped_lines_to_file(tmp_path):
    log_file = tmp_path / "logs" / "test.log"
    logger = setup_logging("INFO", log_file)
    logger.info("hello")
    for handler in logger.handlers:
        handler.flush()

    line = log_file.read_text().strip()
    assert "+05:30" in line
    assert "INFO" in line
    assert line.endswith("trading: hello")


def test_repeated_setup_does_not_duplicate_handlers(tmp_path):
    setup_logging("INFO", tmp_path / "a.log")
    logger = setup_logging("DEBUG", tmp_path / "a.log")
    assert len(logger.handlers) == 2
    assert logger.level == logging.DEBUG


def test_child_loggers_inherit_handlers(tmp_path):
    log_file = tmp_path / "child.log"
    setup_logging("INFO", log_file)
    logging.getLogger("trading.data").warning("child message")
    for handler in logging.getLogger("trading").handlers:
        handler.flush()
    assert "trading.data: child message" in log_file.read_text()
