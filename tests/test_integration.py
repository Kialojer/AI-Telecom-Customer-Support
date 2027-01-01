"""Integration checks: real FastAPI validation + compiled LangGraph, synthetic data."""
import os
import unittest
from copy import deepcopy
from decimal import Decimal
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import graph
import main
import postgres


class DemoIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        self.customer = deepcopy(postgres.DEMO_CUSTOMERS[0])
        graph.cached_offer.cache_clear()
        self._env_patch = patch.dict(os.environ, {'OPENAI_API_KEY': '', 'LANGSMITH_TRACING': 'false'})
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)

    def post(self, message, customer=None):
        with patch.object(main, 'get_random_customer', return_value=customer or self.customer) as loader:
            response = self.client.post('/webhook/demo', json={'message': message})
        self.assertEqual(response.status_code, 200, response.text)
        loader.assert_called_once_with()
        data = response.json()
        self.assertEqual(data['customer_id'], (customer or self.customer)['id'])
        self.assertTrue(data['demo'])
        self.assertTrue(data['reply'])
        return data

    def test_technical_support(self):
        for message in ('Minha internet esta lenta', 'Preciso de suporte tecnico',
                        'Minha conexao caiu', 'A internet nao funciona', 'SEM   INTERNET'):
            with self.subTest(message=message):
                data = self.post(message)
                self.assertEqual(data['intent'], 'support')
                self.assertTrue(data['handoff'])
                self.assertEqual(data['queue'], 'customer_service')

    def test_human_handoff_and_cancellation(self):
        for message in ('Quero um atendente', 'Quero falar com humano',
                        'Quero falar com uma pessoa', 'Quero cancelar', 'Cancelamento do plano'):
            with self.subTest(message=message):
                data = self.post(message)
                self.assertEqual((data['intent'], data['handoff'], data['queue']),
                                 ('support', True, 'customer_service'))

    def test_billing_uses_each_supplied_snapshot(self):
        for customer in postgres.DEMO_CUSTOMERS:
            with self.subTest(customer=customer['id']):
                data = self.post('Quero minha fatura', customer)
                self.assertEqual(data['intent'], 'billing')
                self.assertIn(customer['invoice_total'], data['reply'])
                self.assertFalse(data['handoff'])
                self.assertIsNone(data['queue'])

    def test_accented_billing(self):
        self.assertEqual(self.post('Qual e a cobran\u00e7a?')['intent'], 'billing')

    def test_sales_routes_and_matches_interests(self):
        for message in ('Tem alguma oferta?', 'Quero contratar um novo plano',
                        'Quero comprar', 'Vendas', 'Promo\u00e7\u00e3o'):
            with self.subTest(message=message):
                data = self.post(message)
                self.assertEqual(data['intent'], 'offer')
                self.assertIn('streaming', data['reply'])
                self.assertFalse(data['handoff'])
                self.assertIsNone(data['queue'])
        self.assertIn('upgrade de internet', self.post('Ofertas', postgres.DEMO_CUSTOMERS[1])['reply'])

    def test_refused_consent_never_accesses_catalogue(self):
        with patch.object(graph, 'cached_offer', side_effect=AssertionError('consent bypass')):
            data = self.post('Quero uma oferta', postgres.DEMO_CUSTOMERS[2])
        self.assertEqual(data['intent'], 'offer')
        self.assertIn('nao autoriza', data['reply'])
        self.assertNotIn('R$', data['reply'])

    def test_consent_checked_after_cache_hit_and_on_each_request(self):
        customer = deepcopy(self.customer)
        self.post('Oferta', customer)
        self.post('Oferta', customer)
        self.assertEqual(graph.cached_offer.cache_info().hits, 1)
        before = graph.cached_offer.cache_info()
        customer['marketing_opt_in'] = False
        self.assertIn('nao autoriza', self.post('Oferta', customer)['reply'])
        self.assertEqual(graph.cached_offer.cache_info(), before)

    def test_missing_or_malformed_consent_fails_closed(self):
        for consent in (None, 'false', 'true', 1):
            customer = deepcopy(self.customer)
            customer['marketing_opt_in'] = consent
            with self.subTest(consent=consent):
                self.assertIn('nao autoriza', graph.respond(customer, 'Oferta')['reply'])
        del customer['marketing_opt_in']
        self.assertIn('nao autoriza', graph.respond(customer, 'Oferta')['reply'])

    def test_consent_does_not_block_requested_billing_or_support(self):
        customer = postgres.DEMO_CUSTOMERS[2]
        self.assertEqual(self.post('Fatura', customer)['intent'], 'billing')
        self.assertEqual(self.post('Suporte', customer)['intent'], 'support')

    def test_no_matching_offer(self):
        self.customer['interests'] = []
        self.assertIn('Nao encontrei', self.post('Oferta')['reply'])

    def test_faq_and_no_substring_false_positive(self):
        for message in ('Ola', 'Quero contato', 'Estou em contato'):
            with self.subTest(message=message):
                data = self.post(message)
                self.assertEqual(data['intent'], 'faq')
                self.assertIn(self.customer['plan'], data['reply'])
                self.assertFalse(data['handoff'])
                self.assertIsNone(data['queue'])

    def test_support_priority_then_billing_then_sales(self):
        self.assertEqual(self.post('Fatura e internet lenta, quero oferta')['intent'], 'support')
        self.assertEqual(self.post('Fatura e oferta')['intent'], 'billing')

    def test_no_cross_request_handoff_state(self):
        self.post('Atendente')
        data = self.post('Fatura')
        self.assertFalse(data['handoff'])
        self.assertIsNone(data['queue'])

    def test_invalid_requests(self):
        for body in ({}, {'message': ''}, {'message': ' \n\t'}, {'message': 'x' * 2001},
                     {'message': None}, {'message': 42}):
            with self.subTest(body=str(body)[:80]), patch.object(main, 'get_random_customer') as loader:
                self.assertEqual(self.client.post('/webhook/demo', json=body).status_code, 422)
                loader.assert_not_called()

    def test_health_and_random_profile_flow(self):
        self.assertEqual(self.client.get('/health').json(), {'status': 'ok', 'mode': 'synthetic-demo'})
        response = self.client.post('/webhook/demo', json={'message': 'Fatura'})
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json()['customer_id'], {c['id'] for c in postgres.DEMO_CUSTOMERS})

    def test_customer_loader_returns_independent_copy(self):
        with patch.object(postgres.random, 'choice', return_value=postgres.DEMO_CUSTOMERS[0]):
            one = postgres.get_random_customer()
            one['interests'].append('changed')
            self.assertNotIn('changed', postgres.get_random_customer()['interests'])

    def test_cache_version_and_bound(self):
        graph.cached_offer(('internet',), 'v1')
        graph.cached_offer(('internet',), 'v2')
        self.assertEqual(graph.cached_offer.cache_info().misses, 2)
        for number in range(40):
            graph.cached_offer((), str(number))
        self.assertEqual(graph.cached_offer.cache_info().currsize, 32)


class PostgresAdapterTests(unittest.TestCase):
    """Adapter contract tests use a mocked connection, not a live SQL server."""
    def test_parameterized_lookup_decimal_and_missing_id(self):
        import psycopg
        row = deepcopy(postgres.DEMO_CUSTOMERS[0])
        row['invoice_total'] = Decimal('99.90')
        conn = MagicMock()
        conn.execute.return_value.fetchone.side_effect = [row, None]
        with patch.dict(os.environ, {'DATABASE_URL': 'postgresql://synthetic-test'}), \
                patch.object(psycopg, 'connect') as connect:
            connect.return_value.__enter__.return_value = conn
            customer = postgres.load_customer_from_postgres("id' OR 1=1 --")
            self.assertEqual(customer['invoice_total'], '99,90')
            self.assertIn('99,90', graph.respond(customer, 'Fatura')['reply'])
            sql, params = conn.execute.call_args.args
            self.assertIn('WHERE id = %s', sql)
            self.assertNotIn("OR 1=1", sql)
            self.assertEqual(params, ("id' OR 1=1 --",))
            self.assertIsNone(postgres.load_customer_from_postgres('missing'))
            self.assertEqual(connect.call_args.kwargs['connect_timeout'], 5)


class OpenAILLMTests(unittest.TestCase):
    """Verify ChatOpenAI integration, multi-turn UUID memory, single-loop LLM budgets, and LGPD."""

    def _mock_llm(self, reply_text: str, tool_calls=None):
        llm = MagicMock()
        llm.bind_tools.return_value = llm
        llm.invoke.return_value = MagicMock(content=reply_text, tool_calls=tool_calls or [])
        return llm

    def test_openai_reply_uses_grounded_context_and_multi_turn_uuid(self):
        mock_llm = self._mock_llm("Ola Ana! Sua fatura e de R$ 99,90.")
        customer = deepcopy(postgres.DEMO_CUSTOMERS[0])
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'sk-test-key', 'OPENAI_MODEL': 'gpt-6-luna', 'LANGSMITH_TRACING': 'false'}), \
                patch.object(graph, 'ChatOpenAI', return_value=mock_llm) as chat_cls:
            r1 = graph.respond(customer, "Quero ver minha fatura")
            r2 = graph.respond(customer, "Obrigado!", thread_id=r1["thread_id"])
        self.assertEqual(r1["intent"], "billing")
        self.assertEqual(r1["reply"], "Ola Ana! Sua fatura e de R$ 99,90.")
        self.assertEqual(r1["llm_calls"], 1)
        self.assertEqual(r2["llm_calls"], 0)
        self.assertTrue(r2["fast_path"])
        self.assertEqual(mock_llm.invoke.call_count, 1)
        self.assertEqual(r1["thread_id"], r2["thread_id"])
        self.assertGreaterEqual(len(r2["messages"]), 4)
        chat_cls.assert_called_with(
            model='gpt-6-luna',
            api_key='sk-test-key',
            timeout=20,
            max_retries=0,
            store=False,
            reasoning_effort='none',
        )

    def test_fast_path_greeting_uses_zero_llm_calls_and_typo_uses_single_call(self):
        mock_llm = self._mock_llm("I can help troubleshoot your technical issue right away.")
        customer = deepcopy(postgres.DEMO_CUSTOMERS[0])
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'sk-test-key', 'LANGSMITH_TRACING': 'false'}), \
                patch.object(graph, 'ChatOpenAI', return_value=mock_llm):
            hi = graph.respond(customer, "hi", lang="en")
            self.assertEqual(hi["llm_calls"], 0)
            self.assertTrue(hi["fast_path"])
            self.assertEqual(mock_llm.invoke.call_count, 0)

            typo = graph.respond(customer, "i have tecnical problem", lang="en")
            self.assertEqual(typo["llm_calls"], 1)
            self.assertEqual(mock_llm.invoke.call_count, 1)
            self.assertIn("troubleshoot", typo["reply"])
            sys_msg = mock_llm.invoke.call_args.args[0][0].content
            self.assertIn("Respond strictly in English", sys_msg)

    def test_openai_respects_custom_base_url_and_lgpd_consent(self):
        mock_llm = self._mock_llm("Sem problemas, Carla! Posso ajudar com seu plano atual.")
        customer = deepcopy(postgres.DEMO_CUSTOMERS[2])  # marketing_opt_in=False
        with patch.dict(os.environ, {
            'OPENAI_API_KEY': 'sk-local',
            'OPENAI_BASE_URL': 'http://localhost:11434/v1',
            'LANGSMITH_TRACING': 'false',
        }), patch.object(graph, 'ChatOpenAI', return_value=mock_llm) as chat_cls, \
                patch.object(graph, 'cached_offer', side_effect=AssertionError('consent bypass')):
            res = graph.respond(customer, "Tem alguma oferta?")
        self.assertEqual(res["intent"], "offer")
        self.assertEqual(res["reply"], "Sem problemas, Carla! Posso ajudar com seu plano atual.")
        self.assertEqual(res["llm_calls"], 1)
        chat_cls.assert_called_with(
            model='gpt-6-luna',
            api_key='sk-local',
            timeout=20,
            max_retries=0,
            base_url='http://localhost:11434/v1',
            temperature=0.2,
        )


class InteractiveUITests(unittest.TestCase):
    """Verify two-panel UI route, customer listing, and /api/chat upsell + trace contract."""

    def setUp(self):
        self.client = TestClient(main.app)
        self._env_patch = patch.dict(os.environ, {'OPENAI_API_KEY': ''})
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)

    def test_ui_homepage_and_customers_endpoint(self):
        home = self.client.get('/')
        self.assertEqual(home.status_code, 200)
        self.assertIn('LangGraph Workflow', home.text)

        cust = self.client.get('/api/customers')
        self.assertEqual(cust.status_code, 200)
        self.assertEqual(len(cust.json()['customers']), 3)

    def test_chat_endpoint_returns_department_upsell_and_trace(self):
        # Turn 1: Billing query -> care-first holds upsell until resolution
        res = self.client.post('/api/chat', json={
            'message': 'Quero minha fatura',
            'customer_id': 'demo-ana',
        })
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data['intent'], 'billing')
        self.assertFalse(data['upsell']['show'])
        self.assertFalse(data['upsell']['eligible'])
        self.assertEqual(data['upsell']['reason'], 'awaiting_resolution')
        self.assertIn('agent', data['trace_nodes'])
        self.assertNotIn('classify', data['trace_nodes'])
        self.assertNotIn('upsell', data['trace_nodes'])

        # Turn 2: Customer confirms all good / resolved -> usage-based upsell triggers!
        res_done = self.client.post('/api/chat', json={
            'message': 'Tudo certo, obrigado! Sem problemas.',
            'customer_id': 'demo-ana',
            'thread_id': data['thread_id'],
        })
        done_data = res_done.json()
        self.assertTrue(done_data['upsell']['show'])
        self.assertTrue(done_data['upsell']['eligible'])
        self.assertEqual(done_data['upsell']['reason'], 'post_resolution_usage_match')
        self.assertIn('upsell', done_data['trace_nodes'])

        # Support query -> upsell paused for human handoff
        res_sup = self.client.post('/api/chat', json={
            'message': 'Minha internet esta lenta',
            'customer_id': 'demo-ana',
            'thread_id': data['thread_id'],
        })
        sup_data = res_sup.json()
        self.assertEqual(sup_data['intent'], 'support')
        self.assertTrue(sup_data['handoff'])
        self.assertTrue(sup_data['upsell']['show'])
        self.assertFalse(sup_data['upsell']['eligible'])
        self.assertEqual(sup_data['upsell']['reason'], 'handoff_priority')

        # Non-consented customer (Carla) after resolution -> LGPD blocked upsell
        res_lgpd = self.client.post('/api/chat', json={
            'message': 'Tudo certo, obrigado!',
            'customer_id': 'demo-carla',
        })
        lgpd_data = res_lgpd.json()
        self.assertTrue(lgpd_data['upsell']['show'])
        self.assertFalse(lgpd_data['upsell']['eligible'])
        self.assertEqual(lgpd_data['upsell']['reason'], 'lgpd_no_consent')

    def test_chat_endpoint_supports_english_bilingual_mode(self):
        # Greeting holds upsell
        res_hi = self.client.post('/api/chat', json={
            'message': 'Hi!',
            'customer_id': 'demo-ana',
            'lang': 'en',
        })
        self.assertEqual(res_hi.status_code, 200)
        self.assertFalse(res_hi.json()['upsell']['show'])

        # Wrap-up triggers usage-based English upsell
        res = self.client.post('/api/chat', json={
            'message': 'All good, thanks! Everything is fine.',
            'customer_id': 'demo-ana',
            'thread_id': res_hi.json()['thread_id'],
            'lang': 'en',
        })
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data['lang'], 'en')
        self.assertTrue(data['upsell']['show'])
        self.assertTrue(data['upsell']['eligible'])
        self.assertIn('Streaming bundle', data['upsell']['message'])


class PIIMaskingAndTracingTests(unittest.TestCase):
    """Verify LGPD PII anonymizer masks CPF, Email, and Phone and attaches tags/metadata."""

    def test_pii_anonymizer_masks_cpf_email_and_phone(self):
        payload = {
            'message': 'Meu CPF e 123.456.789-00, email ana.silva@telecom.com.br e tel +55 (11) 91619-9080'
        }
        masked = graph.pii_anonymizer(payload)
        self.assertNotIn('123.456.789-00', masked['message'])
        self.assertNotIn('ana.silva@telecom.com.br', masked['message'])
        self.assertNotIn('91619-9080', masked['message'])
        self.assertIn('<CPF>', masked['message'])
        self.assertIn('<EMAIL>', masked['message'])
        self.assertIn('<PHONE>', masked['message'])

    def test_respond_attaches_tags_metadata_and_masked_callback(self):
        customer = deepcopy(postgres.DEMO_CUSTOMERS[0])
        fake_tracer = MagicMock()
        fake_client = MagicMock()
        with patch.dict(os.environ, {'OPENAI_API_KEY': '', 'VERCEL_ENV': 'production'}), \
                patch.object(graph, '_get_secure_tracer', return_value=(fake_tracer, fake_client)), \
                patch.object(graph.graph, 'invoke', return_value={'intent': 'faq', 'reply': 'ok', 'handoff': False, 'queue': None}) as inv, \
                patch.object(graph, 'wait_for_all_tracers') as waiter:
            graph.respond(customer, 'Oi', lang='pt')
        config = inv.call_args.kwargs['config']
        self.assertIn('telecom-support', config['tags'])
        self.assertIn('env:prod', config['tags'])
        self.assertIn('lang:pt', config['tags'])
        self.assertIn('lgpd:masked', config['tags'])
        self.assertEqual(config['metadata']['customer_tier'], 'Fibra 500 Demo')
        self.assertTrue(config['metadata']['opt_in_marketing'])
        self.assertEqual(config['metadata']['prompt_version'], 'v2.1-react-fast')
        self.assertEqual(config['callbacks'], [fake_tracer])
        waiter.assert_called_once()
        fake_client.flush.assert_called_once()


class ReActGuardrailAndHITLTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        self._env_patch = patch.dict(os.environ, {'OPENAI_API_KEY': '', 'LANGSMITH_TRACING': 'false'})
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)

    def test_multi_step_refund_pauses_for_hitl_and_executes_on_approval(self):
        res = self.client.post('/api/chat', json={
            'message': 'Minha internet caiu ontem e veio cobranca duplicada, quero estorno',
            'customer_id': 'demo-ana',
            'lang': 'pt',
        })
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body['status'], 'pending_approval')
        self.assertIsNotNone(body['pending_approval'])
        tools_used = [t['tool'] for t in body['tool_calls']]
        self.assertEqual(
            tools_used,
            ['check_network_status', 'get_billing_details', 'apply_bill_credit'],
        )
        self.assertIn('hitl', body['trace_nodes'])

        approved = self.client.post('/api/approve', json={
            'thread_id': body['thread_id'],
            'customer_id': 'demo-ana',
            'approved': True,
            'lang': 'pt',
            'pending_action': body['pending_approval'],
        })
        self.assertEqual(approved.status_code, 200)
        app_body = approved.json()
        self.assertEqual(app_body['status'], 'completed')
        self.assertIsNone(app_body['pending_approval'])
        self.assertIn('35.00', app_body['reply'])

    def test_hitl_rejection_leaves_account_unchanged(self):
        res = self.client.post('/api/chat', json={
            'message': 'Quero cancelar meu plano agora',
            'customer_id': 'demo-bruno',
            'lang': 'en',
        })
        body = res.json()
        self.assertEqual(body['status'], 'pending_approval')
        self.assertEqual(body['pending_approval']['tool'], 'change_or_cancel_plan')

        rejected = self.client.post('/api/approve', json={
            'thread_id': body['thread_id'],
            'customer_id': 'demo-bruno',
            'approved': False,
            'lang': 'en',
            'pending_action': body['pending_approval'],
        }).json()
        self.assertIn('rejected', rejected['reply'])
        self.assertEqual(rejected['tool_calls'][-1]['status'], 'rejected')

    def test_guardrails_block_zero_fault_and_over_cap_credits(self):
        no_fault = self.client.post('/api/chat', json={
            'message': 'Quero reembolso de R$ 30 na fatura',
            'customer_id': 'demo-bruno',
        }).json()
        self.assertTrue(no_fault['policy_blocked'])
        self.assertIsNone(no_fault['pending_approval'])
        self.assertEqual(no_fault['tool_calls'][-1]['status'], 'blocked')

        over_cap = self.client.post('/api/chat', json={
            'message': 'Apply a R$ 250 credit refund right now',
            'customer_id': 'demo-ana',
            'lang': 'en',
        }).json()
        self.assertTrue(over_cap['policy_blocked'])
        self.assertIn('100.00', over_cap['reply'])

    def test_tau_bench_eval_endpoint_returns_metrics(self):
        ev = self.client.get('/api/eval')
        self.assertEqual(ev.status_code, 200)
        data = ev.json()
        self.assertTrue(data['available'])
        self.assertEqual(data['report']['scenarios_count'], 12)
        self.assertIn('task_success_rate', data['report']['summary'])
        self.assertIn('tool_selection_accuracy', data['report']['summary'])


if __name__ == '__main__':
    unittest.main()
