"""Keep the tutorial README sections and the runnable chapters in sync."""

import io
import re
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import run_examples

HERE = Path(__file__).resolve().parent
TITLE = re.compile(r"=== (\d+)\. (.+) ===")
SECTION = re.compile(r"^## (\d+)\. (.+)$", re.MULTILINE)


class TutorialSyncTest(unittest.TestCase):
    def test_chapter_titles_match_readme_sections(self):
        sections = {
            int(number): title.strip()
            for number, title in SECTION.findall((HERE / "README.md").read_text())
        }
        chapters = {}
        for chapter in run_examples.CHAPTERS:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                chapter()
            match = TITLE.search(buffer.getvalue())
            self.assertIsNotNone(match, chapter.__name__)
            chapters[int(match.group(1))] = match.group(2).strip()

        self.assertEqual(list(chapters), list(range(1, len(run_examples.CHAPTERS) + 1)))
        for number, title in chapters.items():
            with self.subTest(chapter=number):
                self.assertEqual(sections.get(number), title)


if __name__ == "__main__":
    unittest.main()
