"""
Calendar history page for the desktop GUI.

This module owns previous-session browsing, consistency stats, and the journal
entry popup. It reads saved JSON through JournalHistory.py.
"""

import calendar
from datetime import date

import customtkinter as ctk

from JournalHistory import JournalHistory
from gui.summary_format import (
    BuildSavedJournalEntry,
    BuildTodoBriefSection,
    FormatStats,
    ParseSummarySections,
)
from gui.theme import PrimaryButtonStyle, QuietButtonStyle, SecondaryButtonStyle, Theme


class HistoryPage(ctk.CTkFrame):
    """
    Calendar-style journal history page.
    """

    def __init__(self, App):
        super().__init__(App, fg_color=Theme["app_bg"])

        self.App = App
        Today = date.today()
        self.Year = Today.year
        self.Month = Today.month
        self.History = JournalHistory()
        self.MonthMap = {}

        self.BuildLayout()

    def BuildLayout(self):
        """
        Build the history page widgets.
        """

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        Header = ctk.CTkFrame(self, corner_radius=0, fg_color=Theme["header_bg"])
        Header.grid(row=0, column=0, sticky="ew")
        Header.grid_columnconfigure(0, weight=1)

        Title = ctk.CTkLabel(
            Header,
            text="Journal.AI",
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color=Theme["button_text"],
        )
        Title.grid(row=0, column=0, padx=20, pady=14, sticky="w")

        BackButton = ctk.CTkButton(
            Header,
            text="Back to session",
            width=136,
            command=self.App.ShowSessionPage,
            **SecondaryButtonStyle,
        )
        BackButton.grid(row=0, column=1, padx=(0, 20), pady=12, sticky="e")

        Stats = ctk.CTkFrame(self, fg_color="transparent")
        Stats.grid(row=1, column=0, padx=18, pady=(18, 0), sticky="ew")
        Stats.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self.TotalEntriesLabel = self.BuildStatTile(Stats, 0, "Entries: 0")
        self.JournalDaysLabel = self.BuildStatTile(Stats, 1, "Journal days: 0")
        self.CurrentStreakLabel = self.BuildStatTile(Stats, 2, "Current streak: 0")
        self.LongestStreakLabel = self.BuildStatTile(Stats, 3, "Longest streak: 0")

        Body = ctk.CTkFrame(self, corner_radius=0, fg_color=Theme["app_bg"])
        Body.grid(row=2, column=0, sticky="nsew")
        Body.grid_columnconfigure(0, weight=1)
        Body.grid_rowconfigure(0, weight=1)

        CalendarPanel = ctk.CTkFrame(
            Body,
            fg_color=Theme["panel_bg"],
            border_color=Theme["border"],
            border_width=1,
            corner_radius=18,
        )
        CalendarPanel.grid(row=0, column=0, padx=18, pady=18, sticky="nsew")
        CalendarPanel.grid_columnconfigure(0, weight=1)
        CalendarPanel.grid_rowconfigure(1, weight=1)

        CalendarHeader = ctk.CTkFrame(CalendarPanel, fg_color="transparent")
        CalendarHeader.grid(row=0, column=0, padx=12, pady=12, sticky="ew")
        CalendarHeader.grid_columnconfigure(1, weight=1)

        PrevButton = ctk.CTkButton(
            CalendarHeader,
            text="<",
            width=44,
            height=32,
            command=self.PreviousMonth,
            **QuietButtonStyle,
        )
        PrevButton.grid(row=0, column=0, padx=(0, 8))

        self.MonthTitle = ctk.CTkLabel(
            CalendarHeader,
            text="",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=Theme["ink"],
        )
        self.MonthTitle.grid(row=0, column=1)

        NextButton = ctk.CTkButton(
            CalendarHeader,
            text=">",
            width=44,
            height=32,
            command=self.NextMonth,
            **QuietButtonStyle,
        )
        NextButton.grid(row=0, column=2, padx=(8, 0))

        self.CalendarGrid = ctk.CTkFrame(CalendarPanel, fg_color="transparent")
        self.CalendarGrid.grid(row=1, column=0, padx=12, pady=(0, 12), sticky="nsew")
        for Column in range(7):
            self.CalendarGrid.grid_columnconfigure(Column, weight=1)

        self.CalendarStatusLabel = ctk.CTkLabel(
            CalendarPanel,
            text="Click a highlighted date to open that journal entry.",
            text_color=Theme["muted_ink"],
            font=ctk.CTkFont(size=13),
        )
        self.CalendarStatusLabel.grid(row=2, column=0, padx=12, pady=(0, 12), sticky="w")

    def BuildStatTile(self, Parent, Column, Text):
        """
        Create one compact consistency-stat tile.
        """

        Tile = ctk.CTkFrame(
            Parent,
            fg_color=Theme["panel_bg"],
            border_color=Theme["border"],
            border_width=1,
            corner_radius=12,
        )
        Tile.grid(row=0, column=Column, padx=6, pady=0, sticky="ew")
        Tile.grid_columnconfigure(0, weight=1)

        Label = ctk.CTkLabel(
            Tile,
            text=Text,
            text_color=Theme["ink"],
            font=ctk.CTkFont(size=15, weight="bold"),
        )
        Label.grid(row=0, column=0, padx=12, pady=12)
        return Label

    def Refresh(self):
        """
        Reload history data and redraw the page.
        """

        self.History = JournalHistory()
        self.MonthMap = self.History.GetMonthMap(self.Year, self.Month)
        self.RenderStats()
        self.RenderCalendar()
        self.CalendarStatusLabel.configure(text="Click a highlighted date to open that journal entry.")

    def RenderStats(self):
        """
        Update consistency labels.
        """

        Stats = self.History.GetConsistencyStats()
        self.TotalEntriesLabel.configure(text=f"Entries: {Stats['totalentries']}")
        self.JournalDaysLabel.configure(text=f"Journal days: {Stats['journaldays']}")
        self.CurrentStreakLabel.configure(text=f"Current streak: {Stats['currentstreak']}")
        self.LongestStreakLabel.configure(text=f"Longest streak: {Stats['longeststreak']}")

    def RenderCalendar(self):
        """
        Draw the current month calendar.
        """

        self.ClearFrame(self.CalendarGrid)
        MonthName = calendar.month_name[self.Month]
        self.MonthTitle.configure(text=f"{MonthName} {self.Year}")

        Weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        for Column, Name in enumerate(Weekdays):
            Label = ctk.CTkLabel(
                self.CalendarGrid,
                text=Name,
                font=ctk.CTkFont(weight="bold"),
                text_color=Theme["muted_ink"],
            )
            Label.grid(row=0, column=Column, padx=4, pady=4, sticky="ew")

        MonthCalendar = calendar.Calendar(firstweekday=0).monthdayscalendar(self.Year, self.Month)

        for RowIndex, Week in enumerate(MonthCalendar, start=1):
            for Column, DayNumber in enumerate(Week):
                if DayNumber == 0:
                    Blank = ctk.CTkLabel(self.CalendarGrid, text="", fg_color="transparent")
                    Blank.grid(row=RowIndex, column=Column, padx=4, pady=4, sticky="nsew")
                    continue

                Sessions = self.MonthMap.get(DayNumber, [])
                Text = str(DayNumber)
                Color = Theme["calendar_empty"]
                HoverColor = Theme["calendar_empty_hover"]
                TextColor = Theme["ink"]

                if Sessions:
                    Text = f"{DayNumber}\n{len(Sessions)} entry"
                    if len(Sessions) > 1:
                        Text += "s"
                    Color = Theme["calendar_entry"]
                    HoverColor = Theme["calendar_entry_hover"]

                ButtonArgs = {
                    "text": Text,
                    "height": 72,
                    "fg_color": Color,
                    "hover_color": HoverColor,
                    "text_color": TextColor,
                    "corner_radius": 10,
                    "border_width": 1,
                    "border_color": Theme["border"],
                    "font": ctk.CTkFont(size=14, weight="bold" if Sessions else "normal"),
                    "command": lambda Day=DayNumber: self.OpenDateDetails(Day),
                }

                Button = ctk.CTkButton(self.CalendarGrid, **ButtonArgs)
                Button.grid(row=RowIndex, column=Column, padx=4, pady=4, sticky="nsew")

    def OpenDateDetails(self, DayNumber):
        """
        Open a popup with journal entries saved on the selected day.
        """

        Sessions = self.MonthMap.get(DayNumber, [])
        SelectedDate = date(self.Year, self.Month, DayNumber)

        if not Sessions:
            self.CalendarStatusLabel.configure(
                text=f"No journal entry saved for {SelectedDate.strftime('%B %d, %Y')}."
            )
            return

        self.CalendarStatusLabel.configure(
            text=f"Opened {len(Sessions)} journal entry for {SelectedDate.strftime('%B %d, %Y')}."
        )

        Popup = ctk.CTkToplevel(self)
        Popup.title(SelectedDate.strftime("Journal - %B %d, %Y"))
        Popup.geometry("940x700")
        Popup.minsize(760, 540)
        Popup.configure(fg_color=Theme["app_bg"])
        Popup.transient(self.App)
        Popup.grab_set()
        Popup.grid_columnconfigure(0, weight=1)
        Popup.grid_rowconfigure(1, weight=1)

        Header = ctk.CTkFrame(Popup, corner_radius=0, fg_color=Theme["header_bg"])
        Header.grid(row=0, column=0, sticky="ew")
        Header.grid_columnconfigure(0, weight=1)

        Title = ctk.CTkLabel(
            Header,
            text=SelectedDate.strftime("%B %d, %Y"),
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=Theme["button_text"],
        )
        Title.grid(row=0, column=0, padx=18, pady=14, sticky="w")

        CloseButton = ctk.CTkButton(
            Header,
            text="Close",
            width=88,
            command=Popup.destroy,
            **SecondaryButtonStyle,
        )
        CloseButton.grid(row=0, column=1, padx=18, pady=12, sticky="e")

        Body = ctk.CTkScrollableFrame(Popup, fg_color=Theme["input_bg"], corner_radius=14)
        Body.grid(row=1, column=0, padx=18, pady=18, sticky="nsew")
        Body.grid_columnconfigure(0, weight=1)

        for Index, Session in enumerate(Sessions, start=1):
            self.RenderPopupSessionCard(Body, Index, Session)

    def RenderPopupSessionCard(self, Parent, Index, Session):
        """
        Render one saved journal session in the popup.
        """

        Row = len(Parent.winfo_children())
        Card = ctk.CTkFrame(
            Parent,
            fg_color=Theme["panel_bg"],
            border_color=Theme["border"],
            border_width=1,
            corner_radius=14,
        )
        Card.grid(row=Row, column=0, padx=10, pady=8, sticky="ew")
        Card.grid_columnconfigure(0, weight=1)

        Scores = Session.get("scores", {})
        Summary = Session.get("finalsummary", "") or "No summary stored."
        Sections = ParseSummarySections(Summary)
        JournalEntry = BuildSavedJournalEntry(Sections, Summary)
        TodoBrief = BuildTodoBriefSection(Sections, Summary)
        CreatedTime = Session.get("createddatetime").strftime("%I:%M %p").lstrip("0")
        TitleText = (
            f"Journal entry {Index} | {CreatedTime}"
        )
        Title = ctk.CTkLabel(
            Card,
            text=TitleText,
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=Theme["ink"],
        )
        Title.grid(row=0, column=0, padx=14, pady=(12, 4), sticky="w")

        EntryTitle = ctk.CTkLabel(
            Card,
            text="Journal entry",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=Theme["ink"],
        )
        EntryTitle.grid(row=1, column=0, padx=14, pady=(8, 2), sticky="w")

        EntryLabel = ctk.CTkLabel(
            Card,
            text=JournalEntry,
            wraplength=820,
            justify="left",
            text_color=Theme["ink"],
            font=ctk.CTkFont(size=14),
        )
        EntryLabel.grid(row=2, column=0, padx=14, pady=(0, 10), sticky="w")

        StatsText = FormatStats(Scores)
        StatsTitle = ctk.CTkLabel(
            Card,
            text="Stats",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=Theme["ink"],
        )
        StatsTitle.grid(row=3, column=0, padx=14, pady=(4, 2), sticky="w")

        StatsLabel = ctk.CTkLabel(
            Card,
            text=StatsText,
            justify="left",
            text_color=Theme["muted_ink"],
            font=ctk.CTkFont(size=13),
        )
        StatsLabel.grid(row=4, column=0, padx=14, pady=(0, 10), sticky="w")

        ReminderTitle = ctk.CTkLabel(
            Card,
            text="To-Do Brief",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=Theme["ink"],
        )
        ReminderTitle.grid(row=5, column=0, padx=14, pady=(4, 2), sticky="w")

        ReminderLabel = ctk.CTkLabel(
            Card,
            text=TodoBrief,
            wraplength=820,
            justify="left",
            text_color=Theme["ink"],
            font=ctk.CTkFont(size=14),
        )
        ReminderLabel.grid(row=6, column=0, padx=14, pady=(0, 14), sticky="w")

    def PreviousMonth(self):
        """
        Move the calendar one month back.
        """

        self.Month -= 1
        if self.Month == 0:
            self.Month = 12
            self.Year -= 1
        self.Refresh()

    def NextMonth(self):
        """
        Move the calendar one month forward.
        """

        self.Month += 1
        if self.Month == 13:
            self.Month = 1
            self.Year += 1
        self.Refresh()

    def ClearFrame(self, Frame):
        """
        Remove all child widgets from one frame.
        """

        for Widget in Frame.winfo_children():
            Widget.destroy()
