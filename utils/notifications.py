"""
Desktop Notifications Module

Windows/macOS/Linux native desktop notifications for trading alerts.
"""

import platform
from typing import Optional
from enum import Enum


class NotificationLevel(Enum):
    """Notification priority levels."""
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    SUCCESS = "success"


class DesktopNotifier:
    """
    Cross-platform desktop notifications.
    
    Works on:
    - Windows 10/11 (toast notifications)
    - macOS (notification center)
    - Linux (libnotify)
    """
    
    def __init__(self, app_name: str = "Trading Bot"):
        """
        Initialize notifier.
        
        Args:
            app_name: Application name shown in notifications
        """
        self.app_name = app_name
        self.system = platform.system()
        self._notifier = None
        
        self._init_notifier()
    
    def _init_notifier(self) -> None:
        """Initialize platform-specific notifier."""
        if self.system == "Windows":
            try:
                from win10toast import ToastNotifier
                self._notifier = ToastNotifier()
            except ImportError:
                try:
                    # Fallback to winotify
                    from winotify import Notification
                    self._notifier = "winotify"
                except ImportError:
                    self._notifier = None
        elif self.system == "Darwin":  # macOS
            self._notifier = "osascript"
        else:  # Linux
            self._notifier = "notify-send"
    
    def notify(
        self,
        title: str,
        message: str,
        level: NotificationLevel = NotificationLevel.INFO,
        duration: int = 5,
    ) -> bool:
        """
        Send desktop notification.
        
        Args:
            title: Notification title
            message: Notification message
            level: Notification level (affects icon)
            duration: Display duration in seconds
            
        Returns:
            True if notification sent successfully
        """
        try:
            if self.system == "Windows":
                return self._notify_windows(title, message, duration)
            elif self.system == "Darwin":
                return self._notify_macos(title, message)
            else:
                return self._notify_linux(title, message)
        except Exception as e:
            print(f"Notification failed: {e}")
            return False
    
    def _notify_windows(self, title: str, message: str, duration: int) -> bool:
        """Send Windows notification."""
        if self._notifier is None:
            # Fallback to PowerShell
            import subprocess
            ps_script = f'''
            [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
            $template = [Windows.UI.Notifications.ToastTemplateType]::ToastText02
            $xml = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent($template)
            $text = $xml.GetElementsByTagName("text")
            $text[0].AppendChild($xml.CreateTextNode("{title}")) | Out-Null
            $text[1].AppendChild($xml.CreateTextNode("{message}")) | Out-Null
            $toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
            $notifier = [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("{self.app_name}")
            $notifier.Show($toast)
            '''
            subprocess.run(
                ["powershell", "-Command", ps_script],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
            )
            return True
        
        if hasattr(self._notifier, 'show_toast'):
            # win10toast
            self._notifier.show_toast(
                title,
                message,
                duration=duration,
                threaded=True,
            )
            return True
        elif self._notifier == "winotify":
            from winotify import Notification
            toast = Notification(
                app_id=self.app_name,
                title=title,
                msg=message,
            )
            toast.show()
            return True
        
        return False
    
    def _notify_macos(self, title: str, message: str) -> bool:
        """Send macOS notification."""
        import subprocess
        script = f'display notification "{message}" with title "{title}"'
        subprocess.run(["osascript", "-e", script], capture_output=True)
        return True
    
    def _notify_linux(self, title: str, message: str) -> bool:
        """Send Linux notification."""
        import subprocess
        subprocess.run(["notify-send", title, message], capture_output=True)
        return True
    
    # Convenience methods
    def info(self, title: str, message: str) -> bool:
        """Send info notification."""
        return self.notify(title, message, NotificationLevel.INFO)
    
    def warning(self, title: str, message: str) -> bool:
        """Send warning notification."""
        return self.notify(f"⚠️ {title}", message, NotificationLevel.WARNING)
    
    def critical(self, title: str, message: str) -> bool:
        """Send critical notification."""
        return self.notify(f"🚨 {title}", message, NotificationLevel.CRITICAL)
    
    def success(self, title: str, message: str) -> bool:
        """Send success notification."""
        return self.notify(f"✅ {title}", message, NotificationLevel.SUCCESS)
    
    # Trading-specific notifications
    def trade_opened(self, symbol: str, side: str, quantity: float, price: float) -> bool:
        """Notify trade opened."""
        return self.success(
            f"Trade Opened: {symbol}",
            f"{side} {quantity:.4f} @ ${price:,.2f}"
        )
    
    def trade_closed(self, symbol: str, pnl: float, pnl_pct: float) -> bool:
        """Notify trade closed."""
        emoji = "🟢" if pnl >= 0 else "🔴"
        return self.notify(
            f"{emoji} Trade Closed: {symbol}",
            f"PnL: ${pnl:,.2f} ({pnl_pct:+.2f}%)"
        )
    
    def drawdown_warning(self, drawdown_pct: float) -> bool:
        """Notify drawdown warning."""
        return self.warning(
            "Drawdown Warning",
            f"Portfolio drawdown: {drawdown_pct:.1f}%"
        )
    
    def loss_streak(self, count: int) -> bool:
        """Notify loss streak."""
        return self.critical(
            "Loss Streak Alert",
            f"{count} consecutive losses. Trading paused."
        )


# Global notifier instance
_notifier: Optional[DesktopNotifier] = None


def get_notifier() -> DesktopNotifier:
    """Get or create global notifier instance."""
    global _notifier
    if _notifier is None:
        _notifier = DesktopNotifier()
    return _notifier


def notify(title: str, message: str) -> bool:
    """Quick notification function."""
    return get_notifier().notify(title, message)


# Test function
if __name__ == "__main__":
    notifier = DesktopNotifier()
    notifier.success("Test Notification", "Desktop notifications are working! 🎉")
