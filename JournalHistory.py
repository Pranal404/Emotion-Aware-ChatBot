"""
Load saved journal sessions for the GUI calendar page.

The app stores previous sessions as JSON files under the configured export
folder. This module reads those files, groups them by date, and calculates a
few consistency stats for the history view.
"""

import glob
import json
import os
from collections import defaultdict
from datetime import date, datetime, timedelta

from config import Config


class JournalHistory:
    """
    Read and organize saved journal JSON files.
    """

    def __init__(self):
        ConfigObject = Config()
        self.OutputDir = ConfigObject.ResolvePath(
            ConfigObject.Get("export.outputdir"),
            "Results/sessions",
        )

    def LoadSessions(self):
        """
        Return all saved journal sessions, newest first.
        """

        Pattern = os.path.join(self.OutputDir, "*.json")
        Sessions = []

        for Path in glob.glob(Pattern):
            Session = self.LoadSession(Path)
            if Session:
                Sessions.append(Session)

        Sessions.sort(key=lambda Item: Item["createddatetime"], reverse=True)
        return Sessions

    def LoadSession(self, Path):
        """
        Load one saved session JSON file.
        """

        try:
            with open(Path, "r", encoding="utf-8") as File:
                Payload = json.load(File)
        except Exception:
            return None

        CreatedText = Payload.get("createdat", "")
        CreatedDateTime = self.ParseCreatedAt(CreatedText, Path)
        CreatedDate = CreatedDateTime.date()

        return {
            "path": Path,
            "filename": os.path.basename(Path),
            "createdat": CreatedText,
            "createddatetime": CreatedDateTime,
            "date": CreatedDate,
            "datestring": CreatedDate.isoformat(),
            "metadata": Payload.get("metadata", {}),
            "scores": Payload.get("scores", {}),
            "finalsummary": Payload.get("finalsummary", ""),
            "turns": Payload.get("turns", []),
        }

    def ParseCreatedAt(self, CreatedText, Path):
        """
        Parse the stored timestamp, falling back to file modified time.
        """

        for Format in ("%Y-%m-%d %H:%M:%S", "%Y%m%d_%H%M%S"):
            try:
                return datetime.strptime(CreatedText, Format)
            except ValueError:
                pass

        Timestamp = os.path.getmtime(Path)
        return datetime.fromtimestamp(Timestamp)

    def GroupByDate(self):
        """
        Return a dictionary mapping date objects to saved sessions.
        """

        Groups = defaultdict(list)
        for Session in self.LoadSessions():
            Groups[Session["date"]].append(Session)
        return dict(Groups)

    def GetSessionsForDate(self, DateValue):
        """
        Return sessions for one date object or ISO date string.
        """

        if isinstance(DateValue, str):
            DateValue = date.fromisoformat(DateValue)

        Groups = self.GroupByDate()
        return Groups.get(DateValue, [])

    def GetMonthMap(self, Year, Month):
        """
        Return sessions keyed by day number for one calendar month.
        """

        MonthMap = defaultdict(list)
        for Session in self.LoadSessions():
            SessionDate = Session["date"]
            if SessionDate.year == Year and SessionDate.month == Month:
                MonthMap[SessionDate.day].append(Session)
        return dict(MonthMap)

    def GetConsistencyStats(self):
        """
        Return simple consistency metrics for the history page.
        """

        Sessions = self.LoadSessions()
        JournalDates = sorted({Session["date"] for Session in Sessions})

        if not JournalDates:
            return {
                "totalentries": 0,
                "journaldays": 0,
                "currentstreak": 0,
                "longeststreak": 0,
                "latestdate": "",
            }

        Today = date.today()
        CurrentStreak = 0
        Cursor = Today
        DateSet = set(JournalDates)

        while Cursor in DateSet:
            CurrentStreak += 1
            Cursor -= timedelta(days=1)

        LongestStreak = 1
        RunningStreak = 1

        for Index in range(1, len(JournalDates)):
            PreviousDate = JournalDates[Index - 1]
            CurrentDate = JournalDates[Index]

            if CurrentDate == PreviousDate + timedelta(days=1):
                RunningStreak += 1
            else:
                LongestStreak = max(LongestStreak, RunningStreak)
                RunningStreak = 1

        LongestStreak = max(LongestStreak, RunningStreak)

        return {
            "totalentries": len(Sessions),
            "journaldays": len(JournalDates),
            "currentstreak": CurrentStreak,
            "longeststreak": LongestStreak,
            "latestdate": JournalDates[-1].isoformat(),
        }
