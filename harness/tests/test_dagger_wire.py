import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'swemera_agents'))
from dagger_wire import digest, encode


class WireTest(unittest.TestCase):
    def test_teacher_preserves_order_and_exact_arguments_without_mutation(self):
        canonical = [{'role': 'system', 'content': 'anti-cheat'},
                     {'role': 'assistant', 'content': '', 'reasoning': '思考', 'reasoning_content': '思考',
                      'tool_calls': [{'id': 'a', 'type': 'function', 'function': {'name': 'bash', 'arguments': '{ "command": "echo λ" }'}},
                                     {'id': 'b', 'type': 'function', 'function': {'name': 'bash', 'arguments': 'bad json'}}]},
                     {'role': 'tool', 'tool_call_id': 'a', 'content': 'λ'}]
        before = copy.deepcopy(canonical)
        wire = encode(canonical, 'teacher')
        self.assertEqual(canonical, before)
        self.assertEqual(wire[1]['reasoning_content'], '思考')
        self.assertNotIn('reasoning', wire[1])
        self.assertEqual(wire[1]['tool_calls'], canonical[1]['tool_calls'])
        self.assertEqual(wire[2], canonical[2])
        self.assertNotEqual(digest(wire), digest(canonical))
        self.assertEqual(encode(canonical, 'student'), canonical)

    def test_absent_empty_and_null_reasoning_survive(self):
        for value in (None, ''):
            message = {'role': 'assistant', 'content': '', 'reasoning': value}
            wire = encode([message], 'teacher')[0]
            self.assertIn('reasoning_content', wire)
            self.assertEqual(wire['reasoning_content'], value)
        self.assertNotIn('reasoning_content', encode([{'role': 'assistant', 'content': ''}], 'teacher')[0])
        with self.assertRaises(ValueError):
            encode([], 'other')

if __name__ == '__main__':
    unittest.main()
