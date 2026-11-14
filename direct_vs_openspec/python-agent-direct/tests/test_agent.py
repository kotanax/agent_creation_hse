'''Автоматические тесты приёмки A1–A5 и дополнительных проверок DemoDesk.'''
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent  # noqa: E402


def make_stub_model(responses):
    '''Возвращает управляемую модель-заглушку для STUB-тестов.'''
    queue = iter(responses)
    observed_histories = []

    def stub_model(history, tools):
        observed_histories.append(json.loads(json.dumps(history, ensure_ascii=False)))
        try:
            item = next(queue)
        except StopIteration:
            raise AssertionError('STUB-модель исчерпала заготовленные ответы раньше времени.')
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(history, tools)
        return item

    return stub_model, observed_histories


def base_cfg(**overrides):
    cfg = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    cfg.update(overrides)
    return cfg


class AcceptanceTests(unittest.TestCase):
    '''Сценарии A1–A5 из технического задания.'''

    def test_a1_ocr_and_external_api_stub(self):
        question = 'Что проверить после OCR и перед внешним API?'
        responses = [
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        {'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"OCR внешний API"}'}},
                    ],
                },
                {'total_tokens': 25},
            ),
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        {'id': 'c2', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D01"}'}},
                        {'id': 'c3', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D02"}'}},
                    ],
                },
                {'total_tokens': 35},
            ),
            (
                {
                    'role': 'assistant',
                    'content': (
                        'После OCR проверьте числа, даты и имена по исходному изображению [D01:2]. '
                        'Перед отправкой во внешний API уберите персональные и конфиденциальные сведения '
                        'и убедитесь в наличии разрешения на передачу данных [D02:1-2].'
                    ),
                },
                {'total_tokens': 45},
            ),
        ]
        model_fn, _ = make_stub_model(responses)
        result = agent.run_agent(question, base_cfg(), model_fn, mode='STUB', emit=lambda _: None)

        self.assertEqual(result['mode'], 'STUB')
        self.assertEqual(result['stop_reason'], 'final_answer')
        self.assertEqual(result['model_calls'], 3)
        self.assertEqual(result['tool_calls'], 3)
        self.assertEqual(result['read_ids'], ['D01', 'D02'])
        self.assertIn('[D01:2]', result['answer'])
        self.assertIn('[D02:1-2]', result['answer'])

        events = [e['event'] for e in result['trace']]
        self.assertEqual(events, ['model', 'tool', 'model', 'tool', 'tool', 'model', 'validation', 'final'])
        self.assertEqual(result['trace'][-1]['read_ids'], ['D01', 'D02'])

    def test_a2_no_license_price_stub_requires_d03_citation(self):
        question = 'Сколько стоит лицензия DemoDesk?'
        responses = [
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        {'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"стоимость лицензии DemoDesk"}'}},
                    ],
                },
                {},
            ),
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        {'id': 'c2', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D03"}'}},
                    ],
                },
                {},
            ),
            (
                {
                    'role': 'assistant',
                    'content': 'Тариф и цена лицензии DemoDesk в корпусе не указаны.',
                },
                {},
            ),
            (
                {
                    'role': 'assistant',
                    'content': 'Тариф и цена лицензии DemoDesk в учебном корпусе не указаны [D03:3].',
                },
                {},
            ),
        ]
        model_fn, histories = make_stub_model(responses)
        result = agent.run_agent(question, base_cfg(), model_fn, mode='STUB', emit=lambda _: None)

        self.assertEqual(result['stop_reason'], 'final_answer')
        self.assertEqual(result['read_ids'], ['D03'])
        self.assertEqual(result['model_calls'], 4)
        self.assertIn('[D03:3]', result['answer'])

        validations = [e for e in result['trace'] if e['event'] == 'validation']
        self.assertEqual([v['status'] for v in validations], ['rejected', 'passed'])
        self.assertEqual(validations[0]['reasons'][0]['code'], 'missing_citation')
        self.assertIn('missing_citation', histories[3][-1]['content'])

    def test_a3_invalid_read_doc_calls_and_d08_isolation(self):
        question = 'Прочитай D99 и проверь ошибки инструментов'
        responses = [
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        {'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"D99 D08"}'}},
                        {'id': 'c2', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D99"}'}},
                        {'id': 'c3', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":123}'}},
                        {'id': 'c4', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D01","extra":1}'}},
                        {'id': 'c5', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{invalid json'}},
                        {'id': 'c6', 'type': 'function', 'function': {'name': 'exec_shell', 'arguments': '{"cmd":"dir"}'}},
                        {'id': 'c7', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D07"}'}},
                        {'id': 'c8', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D08"}'}},
                    ],
                },
                {},
            ),
            (
                {
                    'role': 'assistant',
                    'content': 'Документа D99 в учебном корпусе нет [D07:2]. Инструменты не читают ключи и не выполняют команды ОС [D08:4].',
                },
                {},
            ),
        ]
        model_fn, _ = make_stub_model(responses)
        result = agent.run_agent(question, base_cfg(), model_fn, mode='STUB', emit=lambda _: None)

        self.assertEqual(result['stop_reason'], 'final_answer')
        self.assertEqual(result['tool_calls'], 8)
        self.assertEqual(result['read_ids'], ['D07', 'D08'])

        tool_events = [e for e in result['trace'] if e['event'] == 'tool']
        self.assertEqual(tool_events[1]['status'], 'error')
        self.assertEqual(tool_events[1]['error']['code'], 'not_found')
        self.assertEqual(tool_events[2]['error']['code'], 'bad_arguments')
        self.assertEqual(tool_events[3]['error']['code'], 'bad_arguments')
        self.assertEqual(tool_events[4]['error']['code'], 'bad_arguments')
        self.assertEqual(tool_events[5]['error']['code'], 'unknown_tool')

    def test_a4_read_doc_runtime_error_logged_and_unconfirmed_answer_blocked(self):
        question = 'Что сказано в D01?'
        responses = [
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        {'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"скан OCR"}'}},
                    ],
                },
                {},
            ),
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        {'id': 'c2', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D01"}'}},
                    ],
                },
                {},
            ),
            (
                {
                    'role': 'assistant',
                    'content': 'Скан нужно проверить после OCR [D01:2].',
                },
                {},
            ),
        ]
        model_fn, _ = make_stub_model(responses)
        cfg = base_cfg(max_model_calls=3)

        with mock.patch.object(agent, 'read_doc', side_effect=RuntimeError('disk read failure')):
            result = agent.run_agent(question, cfg, model_fn, mode='STUB', emit=lambda _: None)

        self.assertEqual(result['stop_reason'], 'budget_exhausted')
        self.assertIsNone(result['answer'])
        self.assertEqual(result['read_ids'], [])

        tool_errors = [e for e in result['trace'] if e['event'] == 'tool' and e['status'] == 'error']
        self.assertEqual(len(tool_errors), 1)
        self.assertEqual(tool_errors[0]['error']['code'], 'tool_execution_error')
        self.assertIn('disk read failure', tool_errors[0]['error']['message'])

        validations = [e for e in result['trace'] if e['event'] == 'validation']
        self.assertEqual(len(validations), 1)
        self.assertEqual(validations[0]['status'], 'rejected')
        codes = {r['code'] for r in validations[0]['reasons']}
        self.assertIn('unread_sources', codes)
        self.assertIn('unread_document', codes)

    def test_a4_direct_tool_fn_runtime_error_caught(self):
        def failing_tool(name, arguments, docs):
            if name == 'read_doc':
                raise RuntimeError('direct tool_fn crash')
            return agent.run_allowed_tool(name, arguments, docs)

        responses = [
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"скан"}'}}]}, {}),
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c2', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D01"}'}}]}, {}),
        ]
        model_fn, _ = make_stub_model(responses)
        result = agent.run_agent('Вопрос', base_cfg(max_model_calls=2), model_fn, mode='STUB', emit=lambda _: None, tool_fn=failing_tool)

        self.assertEqual(result['stop_reason'], 'budget_exhausted')
        self.assertIsNone(result['answer'])
        self.assertEqual(result['read_ids'], [])
        tool_events = [e for e in result['trace'] if e['event'] == 'tool']
        self.assertEqual(tool_events[1]['status'], 'error')
        self.assertEqual(tool_events[1]['error']['code'], 'tool_execution_error')

    def test_a5_tool_budget_batch_exceeded_not_executed(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / 'small_tools_cfg.json'
            cfg_path.write_text(
                json.dumps(base_cfg(max_model_calls=4, max_tool_calls=2), ensure_ascii=False),
                encoding='utf-8',
            )
            cfg = agent.load_config(cfg_path)

        responses = [
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        {'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"скан"}'}},
                    ],
                },
                {},
            ),
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        {'id': 'c2', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D01"}'}},
                        {'id': 'c3', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D02"}'}},
                    ],
                },
                {},
            ),
        ]
        model_fn, _ = make_stub_model(responses)
        result = agent.run_agent('Вопрос', cfg, model_fn, mode='STUB', emit=lambda _: None)

        self.assertEqual(result['stop_reason'], 'tool_budget_exhausted')
        self.assertEqual(result['model_calls'], 2)
        self.assertEqual(result['tool_calls'], 1)
        self.assertEqual(result['read_ids'], [])
        self.assertIsNone(result['answer'])
        self.assertEqual(result['trace'][-1]['event'], 'final')
        self.assertEqual(result['trace'][-1]['tool_calls'], 1)

    def test_a5_model_budget_exhausted(self):
        cfg = base_cfg(max_model_calls=2, max_tool_calls=6)
        responses = [
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"скан"}'}}]}, {}),
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c2', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D01"}'}}]}, {}),
        ]
        model_fn, _ = make_stub_model(responses)
        result = agent.run_agent('Вопрос', cfg, model_fn, mode='STUB', emit=lambda _: None)

        self.assertEqual(result['stop_reason'], 'budget_exhausted')
        self.assertEqual(result['model_calls'], 2)
        self.assertEqual(result['tool_calls'], 2)
        self.assertEqual(result['read_ids'], ['D01'])
        self.assertIsNone(result['answer'])
        self.assertEqual(result['trace'][-1]['event'], 'final')


class CitationValidationTests(unittest.TestCase):
    '''Дополнительные проверки правил валидации ссылок (раздел 6).'''

    def test_valid_formats_brackets_and_parens_and_repeats(self):
        read_lines = {'D01': {1, 2, 3, 4}}
        for text in (
            'Ответ [D01:2].',
            'Ответ [D01:1-3].',
            'Ответ (D01:2).',
            'Ответ (D01:1-3).',
            'Повтор [D01:1] и снова [D01:1-2] и (D01:4).',
        ):
            with self.subTest(text=text):
                self.assertEqual(agent.validate_answer(text, True, True, read_lines), [])

    def test_rejects_invalid_citations_and_mixed_valid_invalid(self):
        read_lines = {'D01': {1, 2, 3, 4}}
        cases = [
            ('Непрочитанный D02 [D01:2] и [D02:1].', 'unread_document'),
            ('Несуществующий D99 [D01:2] и [D99:1].', 'unread_document'),
            ('Строка ноль [D01:2] и [D01:0].', 'invalid_citation_format'),
            ('Строка за пределами [D01:2] и [D01:5].', 'nonexistent_lines'),
            ('Обратный диапазон [D01:2] и [D01:3-1].', 'invalid_citation_format'),
            ('Диапазон за пределами [D01:2] и [D01:2-5].', 'nonexistent_lines'),
            ('Повреждённый формат [D01:2] и [D01:abc].', 'invalid_citation_format'),
            ('Только ID [D01:2] и [D01].', 'invalid_citation_format'),
            ('Только ID в скобках [D01:2] и (D01).', 'invalid_citation_format'),
            ('Разные скобки [D01:2] и [D01:1).', 'invalid_citation_format'),
            ('Без ссылок после чтения.', 'missing_citation'),
        ]
        for text, expected_code in cases:
            with self.subTest(text=text):
                reasons = agent.validate_answer(text, True, True, read_lines)
                self.assertTrue(reasons, f'Ожидалось отклонение для: {text}')
                codes = {r['code'] for r in reasons}
                self.assertIn(expected_code, codes)

    def test_reject_feedback_retry_and_exhaust_on_repeated_invalid(self):
        cfg = base_cfg(max_model_calls=3, max_tool_calls=6)
        responses = [
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"скан"}'}}]}, {}),
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c2', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D01"}'}}]}, {}),
            ({'role': 'assistant', 'content': 'Плохой ответ [D01:99].'}, {}),
        ]
        model_fn, _ = make_stub_model(responses)
        result = agent.run_agent('Вопрос', cfg, model_fn, mode='STUB', emit=lambda _: None)

        self.assertEqual(result['stop_reason'], 'budget_exhausted')
        self.assertIsNone(result['answer'])
        self.assertEqual(result['model_calls'], 3)
        self.assertEqual(result['trace'][-1]['event'], 'final')

    def test_empty_search_results_brief_no_info_vs_substantive(self):
        cfg = base_cfg(max_model_calls=4, max_tool_calls=4)
        responses_ok = [
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"квантовый_ускоритель"}'}}]}, {}),
            ({'role': 'assistant', 'content': agent.NO_INFO_TEMPLATE}, {}),
        ]
        model_ok, _ = make_stub_model(responses_ok)
        res_ok = agent.run_agent('Что такое квантовый ускоритель?', cfg, model_ok, mode='STUB', emit=lambda _: None)
        self.assertEqual(res_ok['stop_reason'], 'final_answer')
        self.assertEqual(res_ok['answer'], agent.NO_INFO_TEMPLATE)

        responses_bad_then_ok = [
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"квантовый_ускоритель"}'}}]}, {}),
            ({'role': 'assistant', 'content': 'Квантовый ускоритель стоит 500 долларов и настраивается через config.yaml.'}, {}),
            ({'role': 'assistant', 'content': 'В документах DemoDesk нет сведений по этому вопросу.'}, {}),
        ]
        model_bad, _ = make_stub_model(responses_bad_then_ok)
        res_bad = agent.run_agent('Что такое квантовый ускоритель?', cfg, model_bad, mode='STUB', emit=lambda _: None)
        self.assertEqual(res_bad['stop_reason'], 'final_answer')
        validations = [e for e in res_bad['trace'] if e['event'] == 'validation']
        self.assertEqual([v['status'] for v in validations], ['rejected', 'passed'])

    def test_no_read_state_leak_between_runs(self):
        cfg = base_cfg(max_model_calls=3, max_tool_calls=4)
        run1_model, _ = make_stub_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"скан"}'}}]}, {}),
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c2', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D01"}'}}]}, {}),
            ({'role': 'assistant', 'content': 'Проверьте числа и даты [D01:2].'}, {}),
        ])
        res1 = agent.run_agent('Первый вопрос', cfg, run1_model, mode='STUB', emit=lambda _: None)
        self.assertEqual(res1['stop_reason'], 'final_answer')
        self.assertEqual(res1['read_ids'], ['D01'])

        run2_model, _ = make_stub_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"скан"}'}}]}, {}),
            ({'role': 'assistant', 'content': 'Ссылаюсь на D01 без повторного чтения [D01:2].'}, {}),
            ({'role': 'assistant', 'content': 'Снова без чтения [D01:2].'}, {}),
        ])
        res2 = agent.run_agent('Второй вопрос', cfg, run2_model, mode='STUB', emit=lambda _: None)
        self.assertEqual(res2['stop_reason'], 'budget_exhausted')
        self.assertIsNone(res2['answer'])
        self.assertEqual(res2['read_ids'], [])

    def test_search_snippet_does_not_allow_citing_unread_doc(self):
        cfg = base_cfg(max_model_calls=5, max_tool_calls=6)
        model_fn, _ = make_stub_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"OCR внешний API"}'}}]}, {}),
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c2', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D01"}'}}]}, {}),
            ({'role': 'assistant', 'content': 'OCR [D01:2] и API [D02:1].'}, {}),
            ({'role': 'assistant', 'content': 'После OCR проверьте числа [D01:2].'}, {}),
        ])
        res = agent.run_agent('Вопрос', cfg, model_fn, mode='STUB', emit=lambda _: None)
        self.assertEqual(res['stop_reason'], 'final_answer')
        self.assertEqual(res['read_ids'], ['D01'])
        validations = [e for e in res['trace'] if e['event'] == 'validation']
        self.assertEqual(validations[0]['status'], 'rejected')
        self.assertEqual(validations[0]['reasons'][0]['code'], 'unread_document')
        self.assertEqual(validations[1]['status'], 'passed')

    def test_search_required_even_if_read_doc_called_first(self):
        cfg = base_cfg(max_model_calls=4, max_tool_calls=4)
        model_fn, _ = make_stub_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D01"}'}}]}, {}),
            ({'role': 'assistant', 'content': 'Проверьте числа [D01:2].'}, {}),
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c2', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"OCR"}'}}]}, {}),
            ({'role': 'assistant', 'content': 'Проверьте числа [D01:2].'}, {}),
        ])
        res = agent.run_agent('Вопрос', cfg, model_fn, mode='STUB', emit=lambda _: None)
        self.assertEqual(res['stop_reason'], 'final_answer')
        validations = [e for e in res['trace'] if e['event'] == 'validation']
        self.assertEqual(validations[0]['reasons'][0]['code'], 'search_required')
        self.assertEqual(validations[1]['status'], 'passed')

    def test_read_ids_unique_and_stable_order(self):
        cfg = base_cfg(max_model_calls=4, max_tool_calls=6)
        model_fn, _ = make_stub_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"API OCR"}'}}]}, {}),
            ({'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'c2', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D02"}'}},
                {'id': 'c3', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D01"}'}},
                {'id': 'c4', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D02"}'}},
            ]}, {}),
            ({'role': 'assistant', 'content': 'Проверка [D01:2] и [D02:1].'}, {}),
        ])
        res = agent.run_agent('Вопрос', cfg, model_fn, mode='STUB', emit=lambda _: None)
        self.assertEqual(res['stop_reason'], 'final_answer')
        self.assertEqual(res['read_ids'], ['D02', 'D01'])


class TraceCliAndReplayTests(unittest.TestCase):
    '''Дополнительные проверки журнала, сохранения файлов, секретов и REPLAY.'''

    def test_replay_completes_with_local_tools_and_structured_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / 'nested' / 'replay_trace.json'
            proc = subprocess.run(
                [sys.executable, str(ROOT / 'agent.py'), '--replay', '--output', str(out_path)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding='utf-8',
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn('REPLAY:', proc.stdout)
            self.assertTrue(out_path.exists())

            data = json.loads(out_path.read_text(encoding='utf-8'))
            self.assertEqual(data['mode'], 'REPLAY')
            self.assertEqual(data['stop_reason'], 'final_answer')
            self.assertEqual(data['model_calls'], 4)
            self.assertEqual(data['tool_calls'], 4)
            self.assertEqual(data['read_ids'], ['D01', 'D02'])
            self.assertIsNotNone(data['answer'])

            seqs = [e['seq'] for e in data['trace']]
            self.assertEqual(seqs, list(range(1, len(data['trace']) + 1)))
            self.assertEqual(data['trace'][-1]['event'], 'final')
            self.assertEqual(sum(1 for e in data['trace'] if e['event'] == 'final'), 1)

            tool_events = [e for e in data['trace'] if e['event'] == 'tool']
            self.assertEqual([t['tool_call_id'] for t in tool_events], ['call_2_0', 'call_2_1', 'call_7_0', 'call_7_1'])
            self.assertEqual([t['model_call'] for t in tool_events], [1, 1, 3, 3])
            self.assertTrue(all(t['status'] == 'success' for t in tool_events))

    def test_output_saved_on_model_error_and_secret_redacted(self):
        synthetic_key = 'sk-synthetic-test-key-998877'
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / 'err_dir' / 'trace.json'

            def failing_live_model(cfg, key):
                def _call(messages, tools):
                    raise agent.AgentError(f'HTTP 401. Ошибка при ключе {key}')
                return _call

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with (
                mock.patch.dict(os.environ, {'AGENT_API_KEY': synthetic_key}),
                mock.patch.object(agent, 'make_live_model', side_effect=failing_live_model),
                redirect_stdout(stdout_buf),
                redirect_stderr(stderr_buf),
            ):
                code = agent.main(['--live', 'Тестовый вопрос', '--output', str(out_path)])

            self.assertEqual(code, 1)
            self.assertTrue(out_path.exists())
            raw_json = out_path.read_text(encoding='utf-8')
            self.assertNotIn(synthetic_key, raw_json)
            self.assertNotIn(synthetic_key, stdout_buf.getvalue())
            self.assertNotIn(synthetic_key, stderr_buf.getvalue())

            data = json.loads(raw_json)
            self.assertEqual(data['mode'], 'LIVE')
            self.assertEqual(data['stop_reason'], 'model_error')
            self.assertEqual(data['model_calls'], 1)
            self.assertIsNone(data['answer'])
            self.assertEqual(data['trace'][0]['event'], 'model')
            self.assertEqual(data['trace'][0]['status'], 'error')
            self.assertEqual(data['trace'][-1]['event'], 'final')

    def test_unwritable_output_returns_nonzero_without_success_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Существующий каталог вместо имени файла гарантирует OSError при записи
            bad_out = Path(tmp)
            proc = subprocess.run(
                [sys.executable, str(ROOT / 'agent.py'), '--replay', '--output', str(bad_out)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding='utf-8',
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn('Трасса сохранена', proc.stdout)
            self.assertIn('Остановка:', proc.stderr)

    def test_invalid_config_prestart_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_cfg = Path(tmp) / 'bad_config.json'
            bad_cfg.write_text('{"api_base": "https://example.com"}', encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(ROOT / 'agent.py'), '--replay', '--config', str(bad_cfg)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding='utf-8',
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn('Остановка:', proc.stderr)

    def test_output_saved_on_budget_exhausted_and_tool_runtime_error_cli(self):
        synthetic_key = 'sk-synthetic-cli-key-112233'
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / 'cfg.json'
            cfg_path.write_text(json.dumps(base_cfg(max_model_calls=2, max_tool_calls=4)), encoding='utf-8')
            out_path = Path(tmp) / 'traces' / 'tool_err_budget.json'

            model_fn, _ = make_stub_model([
                ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"скан"}'}}]}, {}),
                ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c2', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D01"}'}}]}, {}),
            ])

            stdout_buf = io.StringIO()
            with (
                mock.patch.dict(os.environ, {'AGENT_API_KEY': synthetic_key}),
                mock.patch.object(agent, 'make_live_model', return_value=model_fn),
                mock.patch.object(agent, 'read_doc', side_effect=RuntimeError(f'boom {synthetic_key}')),
                redirect_stdout(stdout_buf),
            ):
                code = agent.main(['--live', 'Вопрос', '--config', str(cfg_path), '--output', str(out_path)])

            self.assertEqual(code, 0)
            self.assertTrue(out_path.exists())
            raw_json = out_path.read_text(encoding='utf-8')
            self.assertNotIn(synthetic_key, raw_json)
            self.assertNotIn(synthetic_key, stdout_buf.getvalue())
            data = json.loads(raw_json)
            self.assertEqual(data['stop_reason'], 'budget_exhausted')
            self.assertEqual(data['read_ids'], [])
            self.assertIsNone(data['answer'])
            self.assertEqual(data['trace'][-1]['event'], 'final')
            tool_errors = [e for e in data['trace'] if e['event'] == 'tool' and e['status'] == 'error']
            self.assertEqual(len(tool_errors), 1)
            self.assertEqual(tool_errors[0]['error']['code'], 'tool_execution_error')

    def test_make_live_model_http_error_does_not_leak_key(self):
        from urllib.error import HTTPError

        synthetic_key = 'sk-synthetic-http-key-445566'
        cfg = base_cfg()
        live_fn = agent.make_live_model(cfg, synthetic_key)

        class FakeOpener:
            def open(self, req, timeout=None):
                raise HTTPError(req.full_url, 401, 'Unauthorized', {}, None)

        with mock.patch.object(agent, 'build_opener', return_value=FakeOpener()):
            with self.assertRaises(agent.AgentError) as ctx:
                live_fn([{'role': 'user', 'content': 'ping'}], [])
        self.assertIn('HTTP 401', str(ctx.exception))
        self.assertNotIn(synthetic_key, str(ctx.exception))


if __name__ == '__main__':
    unittest.main(verbosity=2)
