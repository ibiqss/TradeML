"""The isolated service must never create logs inside immutable releases."""
import os
from pathlib import Path
import subprocess
import sys


def test_journal_mode_does_not_touch_release_files():
    program = '''
from pathlib import Path
from unittest.mock import patch
import logging.handlers
with patch.object(Path, 'mkdir', side_effect=AssertionError('release mkdir')), \
     patch.object(logging.handlers, 'RotatingFileHandler', side_effect=AssertionError('file handler')):
    from live_trading.core.config import BotConfig, logger, trade_logger
    assert BotConfig().exchange_environment == 'paper'
    logger.info('journal operational record')
    trade_logger.info('journal trade record')
'''
    result = subprocess.run([sys.executable, '-B', '-c', program],
                            env=dict(os.environ, TRADEBOT_LOG_MODE='journal'),
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'journal operational record' in result.stderr
    assert 'journal trade record' in result.stderr


def test_installer_and_service_share_journal_environment():
    root = Path(__file__).resolve().parents[1]
    unit = (root/'deploy/systemd/tradebot-reference-worker.service').read_text()
    installer = (root/'deploy/reference_install.py').read_text()
    assert 'Environment=TRADEBOT_LOG_MODE=journal' in unit
    assert "'tradebot','env'" in installer
    assert "'TRADEBOT_LOG_MODE=journal'" in installer
    assert "str(python),'-B'" in installer
