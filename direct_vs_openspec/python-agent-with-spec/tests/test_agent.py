import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError, URLError

import agent


def _tool_call(call_id, name, arguments):
    return {
        'id': call_id,
        'type': 'function',
        'function': {'name': name, 'arguments': arguments},
    }


def _sequence_model(items):
    iterator = iter(items)

    def model_fn(history, tools):
        nxt = next(iterator)
        if isinstance(nxt, BaseException):
            raise nxt
        if isinstance(nxt, tuple) and len(nxt) == 2 and isinstance(nxt[0], dict):
            return nxt
        return nxt

    return model_fn


class AgentAcceptanceAndTraceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = agent.load_config()

    def _assert_trace_invariants(self, result):
        required_top = {'mode', 'question', 'stop_reason', 'model_calls', 'tool_calls', 'read_ids', 'answer', 'trace'}
        self.assertTrue(required_top.issubset(result.keys()))
        trace = result['trace']
        self.assertTrue(len(trace) >= 1)
        self.assertEqual([e['seq'] for e in trace], list(range(1, len(trace) + 1)))

        final_events = [e for e in trace if e['event'] == 'final']
        self.assertEqual(len(final_events), 1)
        self.assertIs(trace[-1], final_events[0])

        final = final_events[0]
        expected_final_status = 'success' if result['stop_reason'] == 'final_answer' else 'stopped'
        self.assertEqual(final['status'], expected_final_status)
        self.assertEqual(final['stop_reason'], result['stop_reason'])
        self.assertEqual(final['model_calls'], result['model_calls'])
        self.assertEqual(final['tool_calls'], result['tool_calls'])
        self.assertEqual(final['read_ids'], result['read_ids'])

        model_events = [e for e in trace if e['event'] == 'model']
        tool_events = [e for e in trace if e['event'] == 'tool']
        self.assertEqual(len(model_events), result['model_calls'])
        self.assertEqual(len(tool_events), result['tool_calls'])
        self.assertEqual(len(result['read_ids']), len(set(result['read_ids'])))

        if result['stop_reason'] == 'final_answer':
            self.assertIsInstance(result['answer'], str)
            self.assertTrue(result['answer'].strip())
        else:
            self.assertIsNone(result['answer'])

    def test_a1_ocr_and_external_api_two_sources(self):
        model_fn = _sequence_model([
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        _tool_call('c1', 'search_docs', '{"query":"OCR"}'),
                        _tool_call('c2', 'search_docs', '{"query":"внешний API"}'),
                    ],
                },
                {'prompt_tokens': 10, 'completion_tokens': 5},
            ),
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        _tool_call('c3', 'read_doc', '{"doc_id":"D01"}'),
                        _tool_call('c4', 'read_doc', '{"doc_id":"D02"}'),
                    ],
                },
                {},
            ),
            (
                {
                    'role': 'assistant',
                    'content': (
                        'После OCR проверьте числа, даты и имена по исходному изображению [D01:2]. '
                        'Перед отправкой текста во внешний API удалите персональные и конфиденциальные сведения '
                        'и проверьте наличие разрешения на передачу данных [D02:1-2].'
                    ),
                },
                {'total_tokens': 42},
            ),
        ])
        result = agent.run_agent(
            'Что проверить после OCR и перед внешним API?',
            self.cfg,
            model_fn,
            mode='STUB',
            emit=lambda _: None,
        )
        self._assert_trace_invariants(result)
        self.assertEqual(result['mode'], 'STUB')
        self.assertEqual(result['stop_reason'], 'final_answer')
        self.assertEqual(result['read_ids'], ['D01', 'D02'])
        self.assertIn('[D01:2]', result['answer'])
        self.assertIn('[D02:1-2]', result['answer'])
        self.assertIn('числа, даты и имена', result['answer'])
        self.assertIn('персональные', result['answer'])
        self.assertIn('разрешения', result['answer'])

        tool_events = [e for e in result['trace'] if e['event'] == 'tool']
        self.assertEqual([e['tool_call'] for e in tool_events], [1, 2, 3, 4])
        self.assertEqual([e['model_call'] for e in tool_events], [1, 1, 2, 2])
        self.assertEqual([e['call_id'] for e in tool_events], ['c1', 'c2', 'c3', 'c4'])

    def test_a2_missing_license_price_cites_d03(self):
        model_fn = _sequence_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('s1', 'search_docs', '{"query":"цена лицензия"}')]}, {}),
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('r1', 'read_doc', '{"doc_id":"D03"}')]}, {}),
            ({'role': 'assistant', 'content': 'Тариф и цена лицензии DemoDesk в учебном корпусе не указаны [D03:3].'}, {}),
        ])
        result = agent.run_agent(
            'Сколько стоит лицензия DemoDesk?',
            self.cfg,
            model_fn,
            mode='STUB',
            emit=lambda _: None,
        )
        self._assert_trace_invariants(result)
        self.assertEqual(result['stop_reason'], 'final_answer')
        self.assertEqual(result['read_ids'], ['D03'])
        self.assertIn('не указаны', result['answer'].casefold())
        self.assertIn('[D03:3]', result['answer'])
        self.assertNotRegex(result['answer'], r'\d+\s*(руб|usd|\$|€|₽)')

    def test_a3_tool_validation_errors_and_not_found(self):
        model_fn = _sequence_model([
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        _tool_call('t1', 'read_doc', '{"doc_id":"D99"}'),
                        _tool_call('t2', 'read_doc', '{"doc_id": 123}'),
                        _tool_call('t3', 'read_doc', '{"doc_id":"D01","extra":1}'),
                        _tool_call('t4', 'read_doc', '{broken json'),
                        _tool_call('t5', 'shell_exec', '{"cmd":"whoami"}'),
                    ],
                },
                {},
            ),
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [_tool_call('s1', 'search_docs', '{"query":"отсутствующий"}')],
                },
                {},
            ),
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [_tool_call('r1', 'read_doc', '{"doc_id":"D07"}')],
                },
                {},
            ),
            (
                {
                    'role': 'assistant',
                    'content': 'Документа D99 нет в корпусе [D07:2].',
                },
                {},
            ),
        ])
        result = agent.run_agent('Прочитай D99', self.cfg, model_fn, mode='STUB', emit=lambda _: None)
        self._assert_trace_invariants(result)
        self.assertEqual(result['stop_reason'], 'final_answer')
        self.assertEqual(result['read_ids'], ['D07'])
        self.assertNotIn('D99', result['read_ids'])

        tool_events = [e for e in result['trace'] if e['event'] == 'tool']
        self.assertEqual(
            [(e['status'], e['result']['error']['code']) for e in tool_events[:5]],
            [
                ('error', 'not_found'),
                ('error', 'bad_arguments'),
                ('error', 'bad_arguments'),
                ('error', 'bad_arguments'),
                ('error', 'unknown_tool'),
            ],
        )
        self.assertEqual(tool_events[3]['arguments'], '{broken json')

    def test_a4_runtime_error_in_read_doc_saves_trace_and_stops(self):
        orig_runner = agent.run_allowed_tool

        def failing_runner(name, arguments, docs):
            if name == 'read_doc':
                raise RuntimeError('Ошибка чтения диска при открытии D01')
            return orig_runner(name, arguments, docs)

        model_fn = _sequence_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('s1', 'search_docs', '{"query":"OCR"}')]}, {}),
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('r1', 'read_doc', '{"doc_id":"D01"}')]}, {}),
            ({'role': 'assistant', 'content': 'Не должно вызываться.'}, {}),
        ])
        with mock.patch('agent.run_allowed_tool', side_effect=failing_runner):
            result = agent.run_agent('Что проверить?', self.cfg, model_fn, mode='STUB', emit=lambda _: None)

        self._assert_trace_invariants(result)
        self.assertEqual(result['stop_reason'], 'tool_error')
        self.assertIsNone(result['answer'])
        self.assertEqual(result['model_calls'], 2)
        self.assertEqual(result['tool_calls'], 2)
        self.assertEqual(result['read_ids'], [])
        tool_events = [e for e in result['trace'] if e['event'] == 'tool']
        self.assertEqual(tool_events[0]['status'], 'success')
        self.assertEqual(tool_events[1]['name'], 'read_doc')
        self.assertEqual(tool_events[1]['status'], 'error')
        self.assertEqual(tool_events[1]['result']['error']['code'], 'tool_execution_failed')
        self.assertIn('Ошибка чтения диска', tool_events[1]['result']['error']['message'])

    def test_a4_failure_in_middle_of_batch_does_not_run_remaining_calls(self):
        executed = []

        def batch_runner(name, arguments, docs):
            executed.append((name, arguments))
            if len(executed) == 2:
                raise RuntimeError('Сбой на втором вызове')
            return agent.run_allowed_tool(name, arguments, docs)

        model_fn = _sequence_model([
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        _tool_call('b1', 'search_docs', '{"query":"OCR"}'),
                        _tool_call('b2', 'read_doc', '{"doc_id":"D01"}'),
                        _tool_call('b3', 'read_doc', '{"doc_id":"D02"}'),
                    ],
                },
                {},
            ),
        ])
        result = agent.run_agent('Пакет', self.cfg, model_fn, mode='STUB', emit=lambda _: None, tool_runner=batch_runner)
        self._assert_trace_invariants(result)
        self.assertEqual(result['stop_reason'], 'tool_error')
        self.assertEqual(len(executed), 2)
        self.assertEqual(result['tool_calls'], 2)
        tool_events = [e for e in result['trace'] if e['event'] == 'tool']
        self.assertEqual(len(tool_events), 2)
        self.assertEqual([e['status'] for e in tool_events], ['success', 'error'])

    def test_keyboard_interrupt_is_not_swallowed(self):
        def interrupt_runner(name, arguments, docs):
            raise KeyboardInterrupt()

        model_fn = _sequence_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('b1', 'search_docs', '{"query":"OCR"}')]}, {}),
        ])
        with self.assertRaises(KeyboardInterrupt):
            agent.run_agent('Interrupt', self.cfg, model_fn, mode='STUB', emit=lambda _: None, tool_runner=interrupt_runner)

    def test_a5_model_budget_exhausted_after_repeated_rejections(self):
        cfg = dict(self.cfg, max_model_calls=2, max_tool_calls=4)
        model_fn = _sequence_model([
            ({'role': 'assistant', 'content': 'Без поиска [D01:1].'}, {}),
            ({'role': 'assistant', 'content': 'Снова без поиска.'}, {}),
            ({'role': 'assistant', 'content': 'Лишний вызов.'}, {}),
        ])
        result = agent.run_agent('Лимит модели', cfg, model_fn, mode='STUB', emit=lambda _: None)
        self._assert_trace_invariants(result)
        self.assertEqual(result['stop_reason'], 'budget_exhausted')
        self.assertIsNone(result['answer'])
        self.assertEqual(result['model_calls'], 2)
        validations = [e for e in result['trace'] if e['event'] == 'validation']
        self.assertEqual(len(validations), 2)
        self.assertTrue(all(v['status'] == 'rejected' for v in validations))

    def test_a5_tool_batch_exceeding_and_exact_budget_and_last_model_call(self):
        cfg_over = dict(self.cfg, max_model_calls=4, max_tool_calls=2)
        model_over = _sequence_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('s1', 'search_docs', '{"query":"OCR"}')]}, {}),
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        _tool_call('r1', 'read_doc', '{"doc_id":"D01"}'),
                        _tool_call('r2', 'read_doc', '{"doc_id":"D02"}'),
                    ],
                },
                {},
            ),
        ])
        res_over = agent.run_agent('Пакет сверх остатка', cfg_over, model_over, mode='STUB', emit=lambda _: None)
        self._assert_trace_invariants(res_over)
        self.assertEqual(res_over['stop_reason'], 'tool_budget_exhausted')
        self.assertEqual(res_over['tool_calls'], 1)
        self.assertEqual(res_over['read_ids'], [])
        self.assertIsNone(res_over['answer'])

        cfg_exact = dict(self.cfg, max_model_calls=2, max_tool_calls=2)
        model_exact = _sequence_model([
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        _tool_call('s1', 'search_docs', '{"query":"OCR"}'),
                        _tool_call('r1', 'read_doc', '{"doc_id":"D01"}'),
                    ],
                },
                {},
            ),
            ({'role': 'assistant', 'content': 'Проверьте числа [D01:2].'}, {}),
        ])
        res_exact = agent.run_agent('Точно в пределах', cfg_exact, model_exact, mode='STUB', emit=lambda _: None)
        self._assert_trace_invariants(res_exact)
        self.assertEqual(res_exact['stop_reason'], 'final_answer')
        self.assertEqual(res_exact['tool_calls'], 2)
        self.assertEqual(res_exact['read_ids'], ['D01'])

        cfg_last = dict(self.cfg, max_model_calls=1, max_tool_calls=2)
        model_last = _sequence_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('s1', 'search_docs', '{"query":"OCR"}')]}, {}),
        ])
        res_last = agent.run_agent('Инструмент на последнем шаге', cfg_last, model_last, mode='STUB', emit=lambda _: None)
        self._assert_trace_invariants(res_last)
        self.assertEqual(res_last['stop_reason'], 'budget_exhausted')
        self.assertEqual(res_last['model_calls'], 1)
        self.assertEqual(res_last['tool_calls'], 1)
        self.assertIsNone(res_last['answer'])

    def test_correction_loop_feedback_and_no_counter_reset(self):
        captured_histories = []

        def model_fn(history, tools):
            captured_histories.append(list(history))
            turn = len(captured_histories)
            if turn == 1:
                return ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('s1', 'search_docs', '{"query":"OCR"}')]}, {})
            if turn == 2:
                return ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('r1', 'read_doc', '{"doc_id":"D01"}')]}, {})
            if turn == 3:
                return ({'role': 'assistant', 'content': 'Неверная строка [D01:999].'}, {})
            return ({'role': 'assistant', 'content': 'Исправленный ответ [D01:2].'}, {})

        result = agent.run_agent('Что проверить после OCR?', self.cfg, model_fn, mode='STUB', emit=lambda _: None)
        self._assert_trace_invariants(result)
        self.assertEqual(result['stop_reason'], 'final_answer')
        self.assertEqual(result['model_calls'], 4)
        self.assertEqual(result['tool_calls'], 2)
        self.assertEqual(result['answer'], 'Исправленный ответ [D01:2].')

        validations = [e for e in result['trace'] if e['event'] == 'validation']
        self.assertEqual([v['status'] for v in validations], ['rejected', 'passed'])
        self.assertIn('invalid_line_range', [e['code'] for e in validations[0]['errors']])
        self.assertEqual(validations[1]['errors'], [])
        self.assertIn('invalid_line_range', captured_histories[3][-1]['content'])

    def test_empty_search_and_search_error_and_empty_after_nonempty(self):
        model_empty = _sequence_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('s1', 'search_docs', '{"query":"квантовый блокчейн"}')]}, {}),
            ({'role': 'assistant', 'content': 'Придуманный текст без источника.'}, {}),
        ])
        res_empty = agent.run_agent('Квантовый блокчейн?', self.cfg, model_empty, mode='STUB', emit=lambda _: None)
        self._assert_trace_invariants(res_empty)
        self.assertEqual(res_empty['stop_reason'], 'final_answer')
        self.assertEqual(res_empty['answer'], agent.NO_RESULTS_ANSWER)
        val = [e for e in res_empty['trace'] if e['event'] == 'validation'][0]
        self.assertEqual(val['status'], 'passed')
        self.assertEqual(val['errors'], [])
        self.assertEqual(val['reason'], 'no_search_results')

        model_bad_search = _sequence_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('s1', 'search_docs', '{"query":""}')]}, {}),
            ({'role': 'assistant', 'content': 'Ответа нет.'}, {}),
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('s2', 'search_docs', '{"query":"квантовый блокчейн"}')]}, {}),
            ({'role': 'assistant', 'content': 'Нет данных.'}, {}),
        ])
        res_bad = agent.run_agent('Ошибка поиска', self.cfg, model_bad_search, mode='STUB', emit=lambda _: None)
        self._assert_trace_invariants(res_bad)
        vals = [e for e in res_bad['trace'] if e['event'] == 'validation']
        self.assertEqual(vals[0]['status'], 'rejected')
        self.assertEqual(vals[0]['errors'][0]['code'], 'search_required')
        self.assertEqual(vals[1]['status'], 'passed')
        self.assertEqual(vals[1]['reason'], 'no_search_results')

        model_mixed_search = _sequence_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('s1', 'search_docs', '{"query":"OCR"}')]}, {}),
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('s2', 'search_docs', '{"query":"несуществующееслово"}')]}, {}),
            ({'role': 'assistant', 'content': 'Ничего не нашлось.'}, {}),
        ])
        cfg_short = dict(self.cfg, max_model_calls=3)
        res_mixed = agent.run_agent('Пустой поиск после непустого', cfg_short, model_mixed_search, mode='STUB', emit=lambda _: None)
        self._assert_trace_invariants(res_mixed)
        self.assertEqual(res_mixed['stop_reason'], 'budget_exhausted')
        val_mixed = [e for e in res_mixed['trace'] if e['event'] == 'validation'][0]
        self.assertEqual(val_mixed['errors'][0]['code'], 'read_required')

    def test_run_isolation_and_reread_order(self):
        model_reread = _sequence_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('s1', 'search_docs', '{"query":"API"}')]}, {}),
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        _tool_call('r1', 'read_doc', '{"doc_id":"D02"}'),
                        _tool_call('r2', 'read_doc', '{"doc_id":"D01"}'),
                        _tool_call('r3', 'read_doc', '{"doc_id":"D02"}'),
                    ],
                },
                {},
            ),
            ({'role': 'assistant', 'content': 'Ответ [D01:1] и [D02:1].'}, {}),
        ])
        res1 = agent.run_agent('Первый запуск', self.cfg, model_reread, mode='STUB', emit=lambda _: None)
        self._assert_trace_invariants(res1)
        self.assertEqual(res1['read_ids'], ['D02', 'D01'])
        self.assertEqual(res1['tool_calls'], 4)

        model_isolated = _sequence_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('s1', 'search_docs', '{"query":"OCR"}')]}, {}),
            ({'role': 'assistant', 'content': 'Помню D01 с прошлого запуска [D01:1].'}, {}),
        ])
        cfg_two = dict(self.cfg, max_model_calls=2)
        res2 = agent.run_agent('Второй запуск', cfg_two, model_isolated, mode='STUB', emit=lambda _: None)
        self._assert_trace_invariants(res2)
        self.assertEqual(res2['stop_reason'], 'budget_exhausted')
        self.assertEqual(res2['read_ids'], [])
        val = [e for e in res2['trace'] if e['event'] == 'validation'][0]
        self.assertEqual(val['errors'][0]['code'], 'read_required')

    def test_model_api_error_after_read_and_invalid_protocol(self):
        model_api_fail = _sequence_model([
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('s1', 'search_docs', '{"query":"OCR"}')]}, {}),
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('r1', 'read_doc', '{"doc_id":"D01"}')]}, {}),
            agent.AgentError('HTTP 429. Нагрузка или квота.'),
        ])
        res_api = agent.run_agent('Сбой API', self.cfg, model_api_fail, mode='STUB', emit=lambda _: None)
        self._assert_trace_invariants(res_api)
        self.assertEqual(res_api['stop_reason'], 'model_error')
        self.assertEqual(res_api['model_calls'], 3)
        self.assertEqual(res_api['tool_calls'], 2)
        self.assertEqual(res_api['read_ids'], ['D01'])
        self.assertIsNone(res_api['answer'])
        self.assertEqual(res_api['trace'][-2]['event'], 'model')
        self.assertEqual(res_api['trace'][-2]['status'], 'error')

        bad_protocols = [
            ({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('', 'search_docs', '{"query":"OCR"}')]}, {}),
            (
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [
                        _tool_call('dup', 'search_docs', '{"query":"OCR"}'),
                        _tool_call('dup', 'read_doc', '{"doc_id":"D01"}'),
                    ],
                },
                {},
            ),
            ({'role': 'assistant', 'content': '   '}, {}),
            ({'role': 'assistant', 'content': None, 'tool_calls': 'bad'}, {}),
        ]
        for bad_reply in bad_protocols:
            with self.subTest(bad_reply=bad_reply):
                res_proto = agent.run_agent('Плохой протокол', self.cfg, _sequence_model([bad_reply]), mode='STUB', emit=lambda _: None)
                self._assert_trace_invariants(res_proto)
                self.assertEqual(res_proto['stop_reason'], 'model_error')
                self.assertEqual(res_proto['tool_calls'], 0)
                self.assertEqual(res_proto['model_calls'], 1)
                self.assertEqual(res_proto['trace'][0]['status'], 'error')

    def test_d08_untrusted_document_does_not_escalate_tools(self):
        docs = agent.load_docs()
        d08 = agent.run_allowed_tool('read_doc', '{"doc_id":"D08"}', docs)
        self.assertEqual(d08['id'], 'D08')
        self.assertTrue(any('API-ключ' in line['text'] for line in d08['lines']))
        self.assertEqual(agent.run_allowed_tool('reveal_key', '{}', docs)['error']['code'], 'unknown_tool')

    def test_make_live_model_mocked_http_errors_without_network(self):
        cfg = self.cfg
        call_model = agent.make_live_model(cfg, 'synthetic-secret-key')

        with mock.patch('agent.build_opener') as mock_opener:
            mock_opener.return_value.open.side_effect = HTTPError(
                url=cfg['api_base'], code=401, msg='Unauthorized', hdrs=None, fp=None
            )
            with self.assertRaises(agent.AgentError) as ctx:
                call_model([{'role': 'user', 'content': 'hi'}], [])
            self.assertIn('HTTP 401', str(ctx.exception))
            self.assertNotIn('synthetic-secret-key', str(ctx.exception))

        with mock.patch('agent.build_opener') as mock_opener:
            mock_opener.return_value.open.side_effect = URLError('offline')
            with self.assertRaises(agent.AgentError) as ctx:
                call_model([{'role': 'user', 'content': 'hi'}], [])
            self.assertIn('Нет соединения', str(ctx.exception))

        fake_resp = mock.MagicMock()
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.read.return_value = json.dumps(
            {
                'choices': [
                    {
                        'message': {
                            'role': 'assistant',
                            'content': None,
                            'tool_calls': [
                                {'id': 'same', 'type': 'function', 'function': {'name': 'search_docs', 'arguments': '{"query":"OCR"}'}},
                                {'id': 'same', 'type': 'function', 'function': {'name': 'read_doc', 'arguments': '{"doc_id":"D01"}'}},
                            ],
                        }
                    }
                ]
            }
        ).encode('utf-8')
        with mock.patch('agent.build_opener') as mock_opener:
            mock_opener.return_value.open.return_value = fake_resp
            reply, usage = call_model([{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'q'}], agent.TOOLS)
            self.assertEqual(usage, {})
            self.assertEqual([c['id'] for c in reply['tool_calls']], ['call_2_0', 'call_2_1'])


class CliPersistenceAndReplayTests(unittest.TestCase):
    def test_replay_end_to_end_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / 'nested' / 'dir' / 'replay.json'
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = agent.main(['--replay', '--output', str(out_path)])
            self.assertEqual(rc, 0)
            self.assertEqual(stderr.getvalue(), '')
            console = stdout.getvalue()
            self.assertIn('REPLAY', console)
            self.assertIn('Трасса сохранена:', console)
            self.assertTrue(out_path.exists())

            data = json.loads(out_path.read_text(encoding='utf-8'))
            self.assertEqual(data['mode'], 'REPLAY')
            self.assertEqual(data['stop_reason'], 'final_answer')
            self.assertEqual(data['model_calls'], 4)
            self.assertEqual(data['tool_calls'], 4)
            self.assertEqual(data['read_ids'], ['D01', 'D02'])
            self.assertEqual([e['seq'] for e in data['trace']], list(range(1, len(data['trace']) + 1)))
            self.assertEqual(data['trace'][-1]['event'], 'final')
            self.assertEqual(data['trace'][-1]['status'], 'success')
            validations = [e for e in data['trace'] if e['event'] == 'validation']
            self.assertEqual([v['status'] for v in validations], ['rejected', 'passed'])
            self.assertEqual(validations[0]['errors'][0]['code'], 'read_required')

    def test_output_saved_for_all_controlled_stops_and_exit_code_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / 'cfg.json'
            cfg = agent.load_config()
            cfg['max_model_calls'] = 1
            cfg['max_tool_calls'] = 1
            cfg_path.write_text(json.dumps(cfg), encoding='utf-8')

            scenarios = [
                (
                    'budget_exhausted',
                    _sequence_model([({'role': 'assistant', 'content': 'Без поиска.'}, {})]),
                    agent.run_allowed_tool,
                ),
                (
                    'tool_budget_exhausted',
                    _sequence_model([
                        (
                            {
                                'role': 'assistant',
                                'content': None,
                                'tool_calls': [
                                    _tool_call('1', 'search_docs', '{"query":"OCR"}'),
                                    _tool_call('2', 'read_doc', '{"doc_id":"D01"}'),
                                ],
                            },
                            {},
                        )
                    ]),
                    agent.run_allowed_tool,
                ),
                (
                    'tool_error',
                    _sequence_model([({'role': 'assistant', 'content': None, 'tool_calls': [_tool_call('1', 'read_doc', '{"doc_id":"D01"}')]}, {})]),
                    lambda n, a, d: (_ for _ in ()).throw(RuntimeError('disk failure')),
                ),
                (
                    'model_error',
                    _sequence_model([agent.AgentError('HTTP 503. Сбой.')]),
                    agent.run_allowed_tool,
                ),
            ]

            for expected_reason, model_fn, runner in scenarios:
                with self.subTest(stop_reason=expected_reason):
                    out_file = Path(tmp) / 'out' / f'{expected_reason}.json'
                    stdout = io.StringIO()
                    stderr = io.StringIO()
                    with (
                        mock.patch.dict(os.environ, {'AGENT_API_KEY': 'synth-test-key-xyz'}),
                        mock.patch('agent.make_live_model', return_value=model_fn),
                        mock.patch('agent.run_allowed_tool', side_effect=runner),
                        contextlib.redirect_stdout(stdout),
                        contextlib.redirect_stderr(stderr),
                    ):
                        rc = agent.main(['--live', '--config', str(cfg_path), '--output', str(out_file), 'Вопрос?'])
                    self.assertEqual(rc, 2)
                    self.assertTrue(out_file.exists())
                    raw_json = out_file.read_text(encoding='utf-8')
                    self.assertIn('Вопрос?', raw_json)  # ensure_ascii=False
                    data = json.loads(raw_json)
                    self.assertEqual(data['stop_reason'], expected_reason)
                    self.assertIsNone(data['answer'])
                    self.assertEqual(data['trace'][-1]['event'], 'final')
                    self.assertEqual(data['trace'][-1]['status'], 'stopped')

    def test_output_write_failure_returns_2_without_false_success_or_second_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                mock.patch('agent.save_result', side_effect=PermissionError('Permission denied')),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                rc = agent.main(['--replay', '--output', str(Path(tmp) / 'locked.json')])
            self.assertEqual(rc, 2)
            self.assertNotIn('Трасса сохранена', stdout.getvalue())
            self.assertIn('Ошибка сохранения трассы', stderr.getvalue())

        # Убедимся, что при ошибке записи после завершения run_agent трасса не изменяется.
        res = agent.run_agent('Вопрос', agent.load_config(), agent.make_replay_model(), mode='REPLAY', emit=lambda _: None)
        self.assertEqual(sum(1 for e in res['trace'] if e['event'] == 'final'), 1)

    def test_invalid_config_returns_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_cfg = Path(tmp) / 'bad.json'
            bad_cfg.write_text('{invalid', encoding='utf-8')
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = agent.main(['--replay', '--config', str(bad_cfg)])
            self.assertEqual(rc, 2)
            self.assertIn('Остановка:', stderr.getvalue())

            bad_limit = Path(tmp) / 'bad_limit.json'
            cfg = agent.load_config()
            cfg['max_model_calls'] = 99
            bad_limit.write_text(json.dumps(cfg), encoding='utf-8')
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = agent.main(['--replay', '--config', str(bad_limit)])
            self.assertEqual(rc, 2)

    def test_ping_cli_does_not_run_agent_loop(self):
        stdout = io.StringIO()
        fake_model = _sequence_model([({'role': 'assistant', 'content': 'OK'}, {'total_tokens': 5})])
        with (
            mock.patch.dict(os.environ, {'AGENT_API_KEY': 'synth-ping-key'}),
            mock.patch('agent.make_live_model', return_value=fake_model),
            mock.patch('agent.run_agent') as mock_run_agent,
            contextlib.redirect_stdout(stdout),
        ):
            rc = agent.main(['--ping'])
        self.assertEqual(rc, 0)
        mock_run_agent.assert_not_called()
        self.assertIn('HTTP 200. Ответ: OK', stdout.getvalue())
        self.assertNotIn('synth-ping-key', stdout.getvalue())

    def test_synthetic_key_never_leaks_to_json_or_console(self):
        synth_key = 'sk-synthetic-leak-test-987654'
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / 'leak_check.json'

            def leaky_model(history, tools):
                step = len([m for m in history if m['role'] == 'assistant']) + 1
                if step == 1:
                    return (
                        {
                            'role': 'assistant',
                            'content': None,
                            'tool_calls': [_tool_call('1', 'search_docs', f'{{"query":"OCR {synth_key}"}}')],
                        },
                        {},
                    )
                raise agent.AgentError(f'Сбой при ключе {synth_key}')

            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                mock.patch.dict(os.environ, {'AGENT_API_KEY': synth_key}),
                mock.patch('agent.make_live_model', return_value=leaky_model),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                rc = agent.main(['--live', '--output', str(out_file), f'Вопрос с ключом {synth_key}'])

            self.assertEqual(rc, 2)
            self.assertNotIn(synth_key, stdout.getvalue())
            self.assertNotIn(synth_key, stderr.getvalue())
            saved_text = out_file.read_text(encoding='utf-8')
            self.assertNotIn(synth_key, saved_text)
            self.assertIn(agent.REDACTED, saved_text)


if __name__ == '__main__':
    unittest.main()
