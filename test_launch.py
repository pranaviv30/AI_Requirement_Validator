import unittest
from unittest.mock import patch

import launch


class TestLauncher(unittest.TestCase):
    def test_existing_server_opens_root_url_without_starting_duplicate(self):
        with patch("launch.port_is_ready", return_value=True), \
                patch("launch.webbrowser.open") as open_browser:
            launch.main()

        open_browser.assert_called_once_with("http://127.0.0.1:5000/")

    def test_new_server_uses_project_virtual_environment_python(self):
        process = MockProcess()
        with patch("launch.port_is_ready", return_value=False), \
                patch("launch._is_health_ready", return_value=True), \
                patch("launch.subprocess.Popen", return_value=process) as popen, \
                patch("launch.time.sleep"), \
                patch("launch.webbrowser.open"):
            launch.main()

        self.assertEqual(
            popen.call_args.args[0],
            [str(launch.PYTHON), str(launch.PROJECT_ROOT / "app.py")],
        )


class MockProcess:
    def poll(self):
        return None

    def wait(self):
        return 0

    def terminate(self):
        return None


if __name__ == "__main__":
    unittest.main()
