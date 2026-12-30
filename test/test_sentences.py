import json
import pathlib
import subprocess
import unittest

from xiangliu_lid import Xiangliu

HERE = pathlib.Path(__file__).parent
SENTENCES = json.loads((HERE / "sentences.json").read_text("utf-8"))


class Sentences(unittest.TestCase):
    def setUp(self):
        self.model = Xiangliu.load()

    def test_names_each(self):
        for code, text in SENTENCES.items():
            self.assertEqual(self.model.identify(text).code, code)

    def test_agrees_with_javascript(self):
        script = f'import {{ identify }} from "{(HERE.parent / "node.js").as_uri()}"; console.log(JSON.stringify({json.dumps(list(SENTENCES.values()))}.map((t) => identify(t).probability)))'
        there = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True).stdout)
        for text, probability in zip(SENTENCES.values(), there):
            self.assertAlmostEqual(self.model.identify(text).probability, probability, places=4)


if __name__ == "__main__":
    unittest.main()
