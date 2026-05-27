"""
Formatting helpers for final journal output and saved history popups.

These functions are intentionally GUI-free. That makes the LLM output format
easy to test or adjust without opening a CustomTkinter window.
"""

import re
from datetime import date


def FormatFinalResult(Event):
    """
    Convert a finished session event into the text shown on page 1.
    """

    Scores = Event.get("finalscores", {}) or {}
    Summary = Event.get("finalsummary", "")
    Records = Event.get("records", []) or []

    Sections = ParseSummarySections(Summary)
    JournalEntry = BuildJournalEntry(Records, Sections, Summary)
    TodoBrief = BuildTodoBriefSection(Sections, Summary)
    Today = date.today()
    TodayText = f"{Today.strftime('%B')} {Today.day}, {Today.year}"

    Lines = [
        f"Today's Entry - {TodayText}",
        "",
        JournalEntry,
        "",
        "Stats:",
        "",
        FormatStats(Scores),
        "",
        "To-Do Brief:",
        "",
        TodoBrief,
    ]

    return "\n".join(Lines)


def FormatStats(Scores):
    """
    Build the point-wise stats block shared by the result panel and history.
    """

    return "\n".join(
        [
            f"- Overall quality: {Scores.get('overallday', 0)}/10",
            f"- Stress: {Scores.get('stress', 0)}/10",
            f"- Happiness: {Scores.get('happiness', 0)}/10",
            f"- Productivity: {Scores.get('productivity', 0)}/10",
            f"- Dominant emotion: {Scores.get('dominantemotion', '-')}",
            f"- Mismatch count: {Scores.get('mismatchcount', 0)}",
        ]
    )


def ParseSummarySections(Summary):
    """
    Parse LLM sections into a dictionary.

    The prompt asks for numbered headings, but models sometimes return Markdown
    headings like `**Journalentry**`. This parser accepts both so the display
    stays clean even when the model is a little loose with formatting.
    """

    Sections = {}
    CurrentTitle = None
    CurrentLines = []
    PreambleLines = []

    for RawLine in (Summary or "").splitlines():
        Line = RawLine.strip()
        Title = NormalizeSectionTitle(Line)

        if Title:
            if CurrentTitle:
                Sections[CurrentTitle] = "\n".join(CurrentLines).strip()
            elif PreambleLines and Title != "journal entry":
                PreambleText = "\n".join(PreambleLines).strip()
                if PreambleText:
                    Sections["journal entry"] = PreambleText

            CurrentTitle = Title
            CurrentLines = []
        elif CurrentTitle:
            CurrentLines.append(RawLine)
        else:
            PreambleLines.append(RawLine)

    if CurrentTitle:
        Sections[CurrentTitle] = "\n".join(CurrentLines).strip()
    elif PreambleLines:
        PreambleText = "\n".join(PreambleLines).strip()
        if PreambleText:
            Sections["journal entry"] = PreambleText

    return Sections


def NormalizeSectionTitle(Line):
    """
    Return a canonical section title when a line is only a known heading.
    """

    if not Line:
        return None

    Clean = Line.strip()
    Clean = re.sub(r"^\s*\d+\s*[\).:-]\s*", "", Clean)
    Clean = Clean.strip(" \t:-")
    Clean = re.sub(r"^[#>*_\-\s]+", "", Clean)
    Clean = re.sub(r"[#>*_\-\s]+$", "", Clean)
    Clean = Clean.strip(" \t:-")

    Compact = re.sub(r"[^a-z0-9]+", "", Clean.lower())
    TitleMap = {
        "journalentry": "journal entry",
        "todaysentry": "journal entry",
        "todayentry": "journal entry",
        "shortjournalentry": "short journal entry",
        "reflection": "reflection",
        "emotionalpattern": "emotional pattern",
        "emotionpattern": "emotional pattern",
        "todobrief": "to-do brief",
        "todo": "to-do brief",
        "todos": "to-do brief",
        "todolist": "to-do brief",
        "actionbrief": "to-do brief",
        "brief": "to-do brief",
        "remembertomorrow": "remember tomorrow",
        "tomorrowreminders": "remember tomorrow",
        "thingsfortomorrow": "remember tomorrow",
        "overallreflection": "overall reflection",
        "keypatternsbydomain": "key patterns by domain",
        "emotiontextmismatches": "emotion-text mismatches",
        "tomorrowsuggestions": "tomorrow suggestions",
    }

    return TitleMap.get(Compact)


def BuildJournalEntry(Records, Sections, Summary):
    """
    Pick the best journal-entry text from current or older summary formats.
    """

    for Key in ("journal entry", "short journal entry"):
        Entry = Sections.get(Key, "").strip()
        if Entry:
            return CleanBulletText(Entry)

    UserAnswers = [
        Record.get("answertext", "").strip()
        for Record in Records
        if Record.get("answertext", "").strip()
    ]

    if UserAnswers:
        return (
            "Today I took a moment to check in with myself."
            "The details I shared gave shape to the day, even if the app could not rewrite them fully this time."
        )

    return CleanBulletText(Summary) or "No journal entry was recorded for this session."


def BuildSavedJournalEntry(Sections, Summary):
    """
    Build the journal-entry portion for a saved session popup.
    """

    return BuildJournalEntry([], Sections, Summary)


def BuildReflectionSection(Sections, Summary):
    """
    Build the reflection text from the new format, with old-session fallbacks.
    """

    Reflection = Sections.get("reflection", "").strip()
    if Reflection:
        return CleanBulletText(Reflection)

    Parts = []
    for Key in ("overall reflection", "key patterns by domain", "emotion-text mismatches"):
        Text = Sections.get(Key, "").strip()
        if Text and not ("mismatch count: 0" in Text.lower()):
            Parts.append(CleanBulletText(Text))

    if Parts:
        return "\n\n".join(Parts)

    return CleanBulletText(Summary) or "There was not enough detail to identify a strong pattern today."


def BuildEmotionalPatternSection(Sections, Summary):
    """
    Build the emotional-pattern text from the open-ended summary format.
    """

    Pattern = Sections.get("emotional pattern", "").strip()
    if Pattern:
        return CleanBulletText(Pattern)

    return BuildReflectionSection(Sections, Summary)


def BuildTodoBriefSection(Sections, Summary):
    """
    Build the To-Do Brief text from the open-ended summary format.
    """

    TodoBrief = Sections.get("to-do brief", "").strip()
    if TodoBrief:
        return EnsureBulletText(TodoBrief)

    Reminder = Sections.get("remember tomorrow", "").strip()
    if Reminder:
        return EnsureBulletText(Reminder)

    Suggestions = Sections.get("tomorrow suggestions", "").strip()
    if Suggestions:
        return EnsureBulletText(Suggestions)

    return "- No specific tasks or events were captured."


def BuildRememberTomorrowSection(Sections, Summary):
    """
    Backward-compatible wrapper for older callers.
    """

    return BuildTodoBriefSection(Sections, Summary)


def BuildSavedReflection(Sections, Summary):
    """
    Build the saved reflection section for the calendar popup.
    """

    Reflection = Sections.get("reflection", "").strip()
    if Reflection:
        return CleanBulletText(Reflection)

    Parts = []
    for Key in ("overall reflection", "key patterns by domain", "tomorrow suggestions"):
        Text = Sections.get(Key, "").strip()
        if Text:
            Parts.append(CleanBulletText(Text))

    if Parts:
        return "\n\n".join(Parts)

    return CleanBulletText(Summary) or "No reflection was stored for this session."


def CleanBulletText(Text):
    """
    Remove simple bullet markers while preserving useful paragraph spacing.
    """

    Lines = []

    for RawLine in (Text or "").splitlines():
        Line = RawLine.strip()

        if not Line:
            if Lines and Lines[-1] != "":
                Lines.append("")
            continue

        Line = re.sub(r"^[-*]\s*", "", Line)
        Lines.append(Line)

    return "\n".join(Lines).strip()


def EnsureBulletText(Text):
    """
    Ensure each non-empty line is displayed as a bullet point.
    """

    Lines = []

    for RawLine in (Text or "").splitlines():
        Line = RawLine.strip()

        if not Line:
            continue

        Line = re.sub(r"^\d+\s*[\).:-]\s*", "", Line)
        Line = re.sub(r"^[-*]\s*", "", Line).strip()

        if Line:
            Lines.append(f"- {Line}")

    return "\n".join(Lines).strip() or "- No specific tasks or events were captured."
