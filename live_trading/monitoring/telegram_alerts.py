"""
Telegram Alert System

Sends notifications for trades, errors, and daily summaries.
"""

import requests
from typing import Optional
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TelegramAlert:
    """
    Telegram notification system.
    
    Features:
    - Trade entry/exit alerts
    - Error notifications
    - Daily P&L summary
    - Emergency alerts
    """
    
    def __init__(self, bot_token: str, chat_id: str):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.base_url = f"https://api.telegram.org/bot{bot_token}"
        
        # Test connection
        self._test_connection()
    
    def _test_connection(self):
        """Test Telegram bot connection."""
        try:
            url = f"{self.base_url}/getMe"
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                logger.info("✅ Telegram bot connected")
            else:
                logger.error(f"❌ Telegram connection failed: {response.status_code}")
        except Exception as e:
            logger.error(f"❌ Telegram test failed: {e}")
    
    def send_message(self, message: str, parse_mode: str = None) -> bool:
        """Send message to Telegram."""
        try:
            url = f"{self.base_url}/sendMessage"
            payload = {
                'chat_id': self.chat_id,
                'text': message,
            }
            # Only add parse_mode if specified (avoids Markdown parsing errors)
            if parse_mode:
                payload['parse_mode'] = parse_mode
            
            response = requests.post(url, json=payload, timeout=10)
            if response.status_code != 200:
                logger.error(f"❌ Telegram failed: {response.status_code} - {response.text}")
            return response.status_code == 200
            
        except Exception as e:
            logger.error(f"❌ Telegram send failed: {e}")
            return False
    
    def trade_entry_alert(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        quantity: float,
        stop_loss: float,
        take_profit: float,
    ):
        """Alert for trade entry."""
        emoji = "🟢" if side.lower() == "long" else "🔴"
        
        message = f"""
{emoji} *TRADE ENTRY*

Symbol: `{symbol}`
Side: *{side.upper()}*
Entry: `${entry_price:,.2f}`
Quantity: `{quantity}`
Stop Loss: `${stop_loss:,.2f}`
Take Profit: `${take_profit:,.2f}`

Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        self.send_message(message)
    
    def trade_exit_alert(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        exit_price: float,
        pnl: float,
        pnl_pct: float,
        reason: str,
    ):
        """Alert for trade exit."""
        emoji = "✅" if pnl > 0 else "❌"
        side_emoji = "🟢" if side.lower() == "long" else "🔴"
        
        message = f"""
{emoji} *TRADE EXIT*

{side_emoji} {side.upper()} `{symbol}`
Entry: `${entry_price:,.2f}`
Exit: `${exit_price:,.2f}`
P&L: `${pnl:+,.2f}` ({pnl_pct:+.2f}%)
Reason: {reason}

Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        self.send_message(message)
    
    def error_alert(self, error_type: str, error_message: str):
        """Alert for errors."""
        message = f"""
⚠️ *ERROR ALERT*

Type: {error_type}
Message: {error_message}

Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        self.send_message(message)
    
    def daily_summary(
        self,
        trades_count: int,
        wins: int,
        losses: int,
        daily_pnl: float,
        total_pnl: float,
    ):
        """Daily performance summary."""
        win_rate = (wins / trades_count * 100) if trades_count > 0 else 0
        emoji = "📈" if daily_pnl > 0 else "📉"
        
        message = f"""
{emoji} *DAILY SUMMARY*

Trades: {trades_count}
Wins: {wins} | Losses: {losses}
Win Rate: {win_rate:.1f}%

Daily P&L: `${daily_pnl:+,.2f}`
Total P&L: `${total_pnl:+,.2f}`

Date: {datetime.now().strftime('%Y-%m-%d')}
"""
        self.send_message(message)
    
    def kill_switch_alert(self, trigger: str, reason: str = ""):
        """Emergency kill-switch alert."""
        message = f"""
🚨 *KILL-SWITCH ACTIVATED*

Trigger: {trigger}
Reason: {reason}

All positions closed.
Trading halted.

Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        self.send_message(message)
    
    def system_start_alert(self):
        """System startup notification."""
        message = f"""
🤖 *TRADING BOT STARTED*

System: TradeML Live
Status: Active
Mode: Production

Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        self.send_message(message)
    
    def system_stop_alert(self, reason: str = "Manual"):
        """System shutdown notification."""
        message = f"""
🛑 *TRADING BOT STOPPED*

Reason: {reason}

Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        self.send_message(message)


# Example usage
if __name__ == "__main__":
    # Replace with your bot token and chat ID
    # Get token from @BotFather
    # Get chat ID from @userinfobot
    
    telegram = TelegramAlert(
        bot_token="YOUR_BOT_TOKEN",
        chat_id="YOUR_CHAT_ID",
    )
    
    # Test alerts
    telegram.system_start_alert()
    
    telegram.trade_entry_alert(
        symbol="BTCUSDT",
        side="long",
        entry_price=50000,
        quantity=0.1,
        stop_loss=49000,
        take_profit=52000,
    )
