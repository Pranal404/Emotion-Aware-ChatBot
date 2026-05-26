import unittest

from gui.summary_format import (
    BuildJournalEntry,
    BuildTodoBriefSection,
    FormatFinalResult,
    ParseSummarySections,
)


class SummaryFormatTests(unittest.TestCase):
    def test_preamble_before_todo_brief_is_used_as_journal_entry(self):
        summary = (
            "Today started off well, and I felt ready to take on the day.\n"
            "I have a presentation on Friday and a test on Saturday.\n\n"
            "To-Do Brief:\n"
            "- Prepare for the presentation\n"
            "- Study for the test"
        )

        sections = ParseSummarySections(summary)

        self.assertEqual(
            BuildJournalEntry([{"answertext": "real journal detail"}], sections, summary),
            (
                "Today started off well, and I felt ready to take on the day.\n"
                "I have a presentation on Friday and a test on Saturday."
            ),
        )
        self.assertEqual(
            BuildTodoBriefSection(sections, summary),
            "- Prepare for the presentation\n- Study for the test",
        )

    def test_final_result_does_not_use_generic_fallback_for_preamble_summary(self):
        summary = (
            "Today started off well, and I felt ready to take on the day.\n\n"
            "To-Do Brief:\n"
            "- Prepare for the presentation"
        )
        event = {
            "records": [{"answertext": "I felt ready to start the day."}],
            "finalsummary": summary,
            "finalscores": {
                "overallday": 5.09,
                "stress": 4.67,
                "happiness": 4.79,
                "productivity": 5.15,
                "dominantemotion": "neutral",
                "mismatchcount": 0,
            },
        }

        result = FormatFinalResult(event)

        self.assertIn("Today started off well", result)
        self.assertIn("- Prepare for the presentation", result)
        self.assertNotIn("could not rewrite them fully", result)


if __name__ == "__main__":
    unittest.main()
