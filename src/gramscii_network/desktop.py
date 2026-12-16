"""A notification on this computer's screen, for what its owner should act on while the agent runs as a service:
a computer asking to join the network. On a Mac through osascript, on Linux through notify-send when it is there;
nowhere else, and never failing the agent."""

import platform
import shutil
import subprocess
import time

TITLE = "Gramscii Network"
HOURLY = 5  # notifications at most in an hour: anyone on the wifi can knock, and the screen is the owner's


class Notifier:
    def __init__(self):
        self.sent: list[float] = []

    def notify(self, text: str) -> bool:
        """Shows `text`, unless HOURLY notifications were shown in the last hour; whether it was sent."""
        now = time.monotonic()
        self.sent = [moment for moment in self.sent if now - moment < 3600]
        if len(self.sent) >= HOURLY:
            return False
        self.sent.append(now)
        command = _command(text)
        if command is None:
            return False
        try:
            subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            return False
        return True


def _command(text: str) -> list[str] | None:
    # The text goes as an argument, never inside the script, so a name with quotes cannot become AppleScript; and
    # after `--`, so a text starting with a dash cannot become an option, such as osascript's -e, which runs a script.
    if platform.system() == "Darwin":
        script = ["on run argv", f'display notification (item 1 of argv) with title "{TITLE}"', "end run"]
        return ["osascript", *(part for line in script for part in ("-e", line)), "--", text]
    sender = shutil.which("notify-send")
    return [sender, "--", TITLE, text] if sender else None
