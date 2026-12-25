import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import requests

from footy import pipeline


class PipelineDownloadErrorTests(unittest.TestCase):
    def test_connection_error_has_actionable_cli_message(self) -> None:
        stderr = io.StringIO()
        with (
            patch.object(sys, "argv", ["footy", "download"]),
            patch.object(
                pipeline,
                "download_all",
                side_effect=requests.exceptions.ConnectionError(
                    "Failed to resolve football-data.co.uk"
                ),
            ),
            contextlib.redirect_stderr(stderr),
        ):
            with self.assertRaises(SystemExit) as raised:
                pipeline.main()

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("Check your internet/DNS connection", stderr.getvalue())
        self.assertIn("Failed to resolve football-data.co.uk", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
