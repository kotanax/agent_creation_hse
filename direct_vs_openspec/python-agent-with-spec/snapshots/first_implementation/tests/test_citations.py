import unittest

import agent


class CitationValidationTests(unittest.TestCase):
    def _state_with_d01(self, lines=None):
        return agent.RunState(
            history=[],
            search_succeeded=True,
            search_had_results=True,
            read_documents={'D01': set(lines or [1, 2, 3, 4])},
        )

    def test_valid_single_range_parens_leading_zeros_and_repeats(self):
        state = self._state_with_d01([1, 2, 3, 4])
        cases = [
            'Проверьте числа [D01:2].',
            'Порядок действий [D01:1-3].',
            'Совместимая запись (D01:2) и (D01:1-3).',
            'Ведущие нули [D01:02] и [D01:01-03].',
            'Повтор ссылки [D01:2] подтверждается ещё раз [D01:2].',
        ]
        for text in cases:
            with self.subTest(text=text):
                ok, errors, reason, effective = agent.validate_answer(text, state)
                self.assertTrue(ok)
                self.assertEqual(errors, [])
                self.assertIsNone(reason)
                self.assertEqual(effective, text)

    def test_malformed_citations_rejected(self):
        state = self._state_with_d01([1, 2, 3, 4])
        bad_cases = [
            'Только ID [D01].',
            'Только ID (D01).',
            'Буквы вместо строки [D01:abc].',
            'Короткий ID [D1:2].',
            'Длинный ID [D123:2].',
            'Смешанные скобки [D01:2).',
            'Смешанные скобки (D01:2].',
            'Незакрытая ссылка [D01:2',
            'Незакрытая ссылка (D01:2',
            'Пробел после двоеточия [D01: 2].',
            'Пробел после скобки [ D01:2].',
            'Типографское короткое тире [D01:1–3].',
            'Типографское длинное тире [D01:1—3].',
            'Минус вместо дефиса [D01:1−3].',
            'Запятая внутри [D01:1,2].',
            'Строка в кодовом блоке:\n```\n[D01:abc]\n```',
            '> Цитата с ошибкой [D01: 2]',
            'Юникод-цифра [D01:²].',
        ]
        for text in bad_cases:
            with self.subTest(text=text):
                ok, errors, _, effective = agent.validate_answer(text, state)
                self.assertFalse(ok)
                self.assertIsNone(effective)
                codes = [e['code'] for e in errors]
                self.assertIn('malformed_citation', codes)

    def test_valid_plus_malformed_rejects_entire_answer(self):
        state = self._state_with_d01([1, 2, 3, 4])
        text = 'Верная ссылка [D01:2], но рядом повреждённая [D01:abc].'
        ok, errors, _, effective = agent.validate_answer(text, state)
        self.assertFalse(ok)
        self.assertIsNone(effective)
        self.assertEqual([e['code'] for e in errors], ['malformed_citation'])

    def test_unread_source_and_d99(self):
        state = self._state_with_d01([1, 2, 3, 4])
        for text, expected_doc in [
            ('Верная [D01:2] и непрочитанная [D02:1].', 'D02'),
            ('Несуществующий документ [D99:1].', 'D99'),
        ]:
            with self.subTest(text=text):
                ok, errors, _, _ = agent.validate_answer(text, state)
                self.assertFalse(ok)
                unread = [e for e in errors if e['code'] == 'unread_source']
                self.assertTrue(unread)
                self.assertEqual(unread[0]['doc_id'], expected_doc)

    def test_invalid_line_ranges_and_noncontiguous_lines(self):
        state = self._state_with_d01([1, 2, 3, 4])
        invalid_cases = [
            'Строка ноль [D01:0].',
            'Строка за пределами [D01:5].',
            'Обратный диапазон [D01:3-1].',
            'Конец за пределами [D01:3-5].',
            'Далёкий диапазон [D01:999-1000].',
            'Огромный диапазон [D01:1-999999999].',
        ]
        for text in invalid_cases:
            with self.subTest(text=text):
                ok, errors, _, _ = agent.validate_answer(text, state)
                self.assertFalse(ok)
                self.assertIn('invalid_line_range', [e['code'] for e in errors])

        sparse_state = self._state_with_d01([1, 3])
        ok, errors, _, _ = agent.validate_answer('Пропуск строки 2 [D01:1-3].', sparse_state)
        self.assertFalse(ok)
        self.assertIn('invalid_line_range', [e['code'] for e in errors])

    def test_missing_citation_and_plain_id_mention(self):
        state = self._state_with_d01([1, 2, 3, 4])
        for text in [
            'После OCR проверьте числа, даты и имена.',
            'Согласно D01, после OCR проверьте числа.',
            'Документ D01:2 без скобок не считается ссылкой.',
        ]:
            with self.subTest(text=text):
                ok, errors, _, _ = agent.validate_answer(text, state)
                self.assertFalse(ok)
                self.assertEqual([e['code'] for e in errors], ['missing_citation'])

    def test_combined_malformed_and_unread_errors(self):
        state = self._state_with_d01([1, 2, 3, 4])
        ok, errors, _, _ = agent.validate_answer('Плохо [D01:abc] и [D02:1].', state)
        self.assertFalse(ok)
        codes = {e['code'] for e in errors}
        self.assertIn('malformed_citation', codes)
        self.assertIn('unread_source', codes)
        self.assertIn('missing_citation', codes)

    def test_search_and_read_preconditions(self):
        no_search = agent.RunState(history=[])
        ok, errors, _, _ = agent.validate_answer('Ответ [D01:2].', no_search)
        self.assertFalse(ok)
        self.assertEqual([e['code'] for e in errors], ['search_required'])

        snippet_only = agent.RunState(history=[], search_succeeded=True, search_had_results=True)
        ok, errors, _, _ = agent.validate_answer('Ответ (D01:1).', snippet_only)
        self.assertFalse(ok)
        self.assertEqual([e['code'] for e in errors], ['read_required'])

        empty_search = agent.RunState(history=[], search_succeeded=True, search_had_results=False)
        ok, errors, reason, effective = agent.validate_answer('Любой текст модели.', empty_search)
        self.assertTrue(ok)
        self.assertEqual(errors, [])
        self.assertEqual(reason, 'no_search_results')
        self.assertEqual(effective, agent.NO_RESULTS_ANSWER)


if __name__ == '__main__':
    unittest.main()
