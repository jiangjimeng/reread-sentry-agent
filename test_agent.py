import unittest

import agent


class TestReRead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v1 = agent.run("v1")
        cls.v2 = agent.run("v2")

    def test_v2_uses_far_fewer_tokens(self):
        self.assertLess(self.v2["input_tokens"] * 10,
                        self.v1["input_tokens"])

    def test_v2_one_model_call_per_case(self):
        self.assertEqual(self.v2["model_calls"], self.v2["cases"])
        self.assertEqual(self.v1["model_calls"], self.v1["cases"] * 8)

    def test_v2_no_retry_loop(self):
        # Two unknown-sensor cases: v1 burns 5 attempts each, v2 one each.
        self.assertEqual(self.v1["tool_errors"], 10)
        self.assertEqual(self.v2["tool_errors"], 2)

    def test_v2_accuracy_beats_v1(self):
        self.assertGreater(self.v2["correct"], self.v1["correct"])
        self.assertEqual(self.v2["correct"], self.v2["cases"])

    def test_manual_sections_exist(self):
        for section in agent.MANUAL:
            self.assertTrue(agent.tool_lookup_manual(section))
        self.assertGreater(len(agent.tool_lookup_manual()),
                           len(agent.tool_lookup_manual("power")))


if __name__ == "__main__":
    unittest.main()
