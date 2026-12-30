import tempfile
import unittest
from pathlib import Path

from backend.summarization.pdf_generator import convert_text_summary_to_pdf, generate_pdf_report


class PdfGeneratorTests(unittest.TestCase):
    def test_generate_pdf_report(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "test_report.pdf"
            events = [
                {"timestamp": "2026-12-28 09:45:00", "description": "ACCIDENT (CRITICAL): Collision detected"},
                {"timestamp": "2026-12-28 09:46:00", "description": "illegal parking: Vehicle stopped in zone"},
            ]
            res_path = generate_pdf_report(
                pdf_path=pdf_path,
                title="Test Security Summary Report",
                start_time="2026-12-28 09:00:00",
                end_time="2026-12-28 10:00:00",
                events=events,
            )
            self.assertTrue(Path(res_path).exists())
            self.assertTrue(Path(res_path).stat().st_size > 0)

    def test_convert_text_summary_to_pdf(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            txt_path = Path(tmp_dir) / "summary_20261228_094543.txt"
            txt_content = (
                "CCTV interval summary\n"
                "Period: 2026-12-28 09:00:00 - 2026-12-28 10:00:00\n"
                "Events recorded: 1\n"
                "Event video: summary_20261228_094543.mp4\n\n"
                "Event timeline:\n"
                "- 2026-12-28 09:45:43 ACCIDENT: Collision detected\n"
            )
            txt_path.write_text(txt_content, encoding="utf-8")

            pdf_path = convert_text_summary_to_pdf(txt_path)
            self.assertIsNotNone(pdf_path)
            self.assertTrue(pdf_path.exists())
            self.assertTrue(pdf_path.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
