"""
Two-page desktop GUI entry point for the emotion-aware journaling assistant.

The large page implementations live under gui/ so this file stays focused on
app startup, page switching, and shutdown.
"""

try:
    import customtkinter as ctk
except ImportError as Error:
    raise SystemExit(
        "CustomTkinter is required for the GUI. Install it with: pip install customtkinter"
    ) from Error

from gui.history_page import HistoryPage
from gui.session_page import SessionPage
from gui.theme import Theme


class JournalBotApp(ctk.CTk):
    """
    Main application window that switches between session and history pages.
    """

    def __init__(self):
        super().__init__()

        self.title("Journal.AI")
        self.geometry("1340x820")
        self.minsize(1120, 720)
        self.configure(fg_color=Theme["app_bg"])

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.SessionPage = SessionPage(self)
        self.HistoryPage = HistoryPage(self)

        self.SessionPage.grid(row=0, column=0, sticky="nsew")
        self.HistoryPage.grid(row=0, column=0, sticky="nsew")

        self.ShowSessionPage()
        self.protocol("WM_DELETE_WINDOW", self.OnClose)

    def ShowSessionPage(self):
        """
        Show the live journaling page.
        """

        self.SessionPage.tkraise()

    def ShowHistoryPage(self):
        """
        Show the journal calendar page.
        """

        self.HistoryPage.Refresh()
        self.HistoryPage.tkraise()

    def OnClose(self):
        """
        Stop background runtime objects before closing the app.
        """

        self.SessionPage.StopSession()
        self.destroy()


def Main():
    """
    Start the GUI app.
    """

    ctk.set_appearance_mode("system")
    ctk.set_default_color_theme("blue")
    App = JournalBotApp()
    App.mainloop()


if __name__ == "__main__":
    Main()
