"""Exercise live delivery, reconnection and task progress with synthetic model output."""

import asyncio
import json
import threading

import pytest
from fastapi.testclient import TestClient

from agent import AgentState
from pipeline.client import NativeProviderClient
from pipeline.orchestrator import ResearchPipeline
from providers import AssistantTurn, TextChunk, ThinkingChunk
from tests.support import WEB_HEADERS, FakeSearcher, standard_client, wait_web_job
from tests.test_online_literature import Literature, model
from web.app import create_app
from web.presentation import streaming_answer_html
from web.streaming import LiveJob, job_events


def test_provider_delivers_text_before_completion_and_keeps_structured_stages_private(monkeypatch):
    events = []

    def stream(**kwargs):
        yield ThinkingChunk('private reasoning')
        yield TextChunk('first ')
        if 'Generate contract' in kwargs['system']:
            assert events[-1] == {'type': 'answer_delta', 'text': 'first '}
        yield TextChunk('second')
        yield AssistantTurn('first second', [], 20, 5)

    monkeypatch.setattr('pipeline.client.stream', stream)
    client = NativeProviderClient({'model': 'deepseek-flash'})
    client.on_event = events.append
    for stage in ['Guardrails', 'NLU', 'Reflect', 'Grounding', 'Memory']:
        client.complete(stage, 'structured request')
    assert not any(e['type'].startswith('answer') for e in events)
    events.clear()
    assert client.complete('Generate', 'answer question') == 'first second'
    assert [e['text'] for e in events if e['type'] == 'answer_delta'] == ['first ', 'second']
    assert 'private reasoning' not in json.dumps(events)
    assert (client.input_tokens, client.output_tokens) == (120, 30)


def test_partial_citations_and_html_are_safe_and_keep_paper_numbers():
    assert streaming_answer_html('**方法** [paper/chu') == '<p><strong>方法</strong></p>\n'
    html = streaming_answer_html('方法 [paper/chunk]；补充 [other/id]；继续 [paper/next]')
    assert '[1]' in html and '[2]' in html and html.count('[1]') == 2
    assert 'chunk' not in html and 'paper' not in html
    html = streaming_answer_html('<script>alert(1)</script> ![image](https://example.com/a.png)')
    assert '<script>' not in html and '<img' not in html


def test_sse_reconnect_gets_current_answer_without_replaying_tokens():
    class Request:
        disconnected = False

        async def is_disconnected(self):
            return self.disconnected

    async def exercise():
        live, request = LiveJob(), Request()
        live.publish({'type': 'answer_delta', 'text': '第一段'})
        events = job_events(request, live, lambda: {'status': 'completed'})
        first = await anext(events)
        assert 'event: snapshot' in first and '第一段' in first
        await events.aclose()  # Disconnecting a browser does not stop the job.
        live.publish({'type': 'answer_delta', 'text': '第二段'})
        reconnected = job_events(request, live, lambda: {'status': 'completed'})
        snapshot = await anext(reconnected)
        assert '第一段第二段' in snapshot and snapshot.count('第一段') == 1
        live.finish()
        assert 'event: complete' in await anext(reconnected)
        with pytest.raises(StopAsyncIteration):
            await anext(reconnected)

    asyncio.run(exercise())


@pytest.mark.parametrize('reject', [False, True])
def test_repair_resets_stream_and_audit_rejection_replaces_draft(monkeypatch, tmp_path, reject):
    draft = 'Wrong citation [missing/chunk]'
    repaired = 'The method is supported [p1/c1]'
    overrides = {'Generate': [draft, repaired]}
    if reject:
        overrides['Grounding'] = json.dumps({'action': 'refuse', 'claims': [
            {'id': 1, 'kind': 'paper', 'supported': False, 'reason': 'not supported'}]})
    scripted = standard_client(**overrides)

    def stream(**kwargs):
        stage = kwargs['system'].split('Execute only the ')[1].split(' contract')[0]
        value = scripted.complete(stage, kwargs['messages'][0]['content'])
        yield TextChunk(value)
        yield AssistantTurn(value, [], 10, 5)

    monkeypatch.setattr('pipeline.client.stream', stream)
    live, snapshots = LiveJob(), []
    def observe(event):
        live.publish(event)
        snapshots.append((event['type'], live.snapshot()))
    pipeline = ResearchPipeline({'retrieval': {'corpus_dir': str(tmp_path)}},
        client=NativeProviderClient({'model': 'deepseek-flash'}), searcher=FakeSearcher())
    pipeline.set_event_handler(observe)
    result = pipeline.run('Explain the method', AgentState())
    starts = [value for kind, value in snapshots if kind == 'answer_start']
    assert len(starts) == 2 and all(s['answer_html'] == '' for s in starts)
    assert any('The method' in s['answer_html'] for _, s in snapshots)
    final = live.snapshot()['answer_html']
    assert 'Wrong citation' not in final
    assert ('The method' in final) is not reject
    assert result.action == ('refuse' if reject else 'answer')
    assert result.usage['call_count'] == 6
    if not reject:
        assert result.references[0]['number'] == 1
        assert result.references[0]['paper_id'] == 'p1'


@pytest.mark.parametrize('failure', [False, True])
def test_web_pending_answer_is_visible_before_job_finishes_and_failure_closes_stream(monkeypatch, tmp_path, failure):
    started, release = threading.Event(), threading.Event()
    scripted = standard_client()

    def stream(**kwargs):
        stage = kwargs['system'].split('Execute only the ')[1].split(' contract')[0]
        text = scripted.complete(stage, kwargs['messages'][0]['content'])
        if stage == 'Generate':
            yield TextChunk('The method ')
            started.set()
            assert release.wait(5)
            if failure:
                raise ConnectionError('synthetic broken stream')
            yield TextChunk('is supported [p1/c1]')
        else:
            yield TextChunk(text)
        yield AssistantTurn(text, [], 10, 5)

    monkeypatch.setattr('pipeline.client.stream', stream)
    config = {'model': 'deepseek-flash', 'retrieval': {'corpus_dir': str(tmp_path / 'corpus')}}
    def factory(runtime):
        return ResearchPipeline(runtime, client=NativeProviderClient(runtime), searcher=FakeSearcher())
    app = create_app(config, tmp_path / 'workspace', pipeline_factory=factory)
    with TestClient(app, headers=WEB_HEADERS) as client:
        sid = client.post('/api/sessions').json()['id']
        job = client.post(f'/api/sessions/{sid}/messages', json={'question': 'Explain method'}).json()
        try:
            assert started.wait(3)
            live = app.state.workspace.live_jobs[job['id']]
            assert 'The method' in live.snapshot()['answer_html']
            assert client.get('/api/jobs/' + job['id']).json()['status'] == 'running'
            assert client.get(f'/api/sessions/{sid}').json()['metrics']['usage']['call_count'] == 0
        finally:
            release.set()
        final = wait_web_job(client, job)
        response = client.get(f'/api/jobs/{job["id"]}/events')
        assert response.headers['content-type'].startswith('text/event-stream')
        assert response.headers['x-accel-buffering'] == 'no'
        assert response.text.count('event: complete') == 1
        assert 'event: snapshot' not in response.text
        assert final['result']['action'] == ('refuse' if failure else 'answer')
        if failure:
            assert 'The method' not in final['result']['answer_html']
        else:
            assert 'data-reference="1"' in final['result']['answer_html']
        assert job['id'] not in app.state.workspace.live_jobs
        assert client.get('/api/jobs/missing/events').status_code == 404


@pytest.mark.parametrize('index_failure', [False, True])
def test_online_acknowledgement_precedes_search_and_counts_follow_actual_import(tmp_path, index_failure):
    config = {'model': 'deepseek-flash', 'retrieval': {'corpus_dir': str(tmp_path / 'corpus')}}
    started, release = threading.Event(), threading.Event()
    observations = []

    def factory(runtime):
        pipeline = ResearchPipeline(runtime, client=model(importing=True), searcher=FakeSearcher())
        set_handler = pipeline.set_event_handler
        def observe(handler):
            def publish(event):
                observations.append(event)
                handler(event)
            set_handler(publish)
        pipeline.set_event_handler = observe
        return pipeline

    class SlowLiterature(Literature):
        def search(self, *args):
            assert any(e['type'] == 'acknowledgement' for e in observations)
            started.set()
            assert release.wait(5)
            return super().search(*args)

    app = create_app(config, tmp_path / 'workspace', pipeline_factory=factory)
    workspace = app.state.workspace
    workspace.literature = SlowLiterature()
    def index():
        assert len(workspace.library.papers()) == 2
        if index_failure:
            raise RuntimeError('synthetic index failure')
    workspace.index_builder = index
    with TestClient(app, headers=WEB_HEADERS) as client:
        sid = client.post('/api/sessions').json()['id']
        job = client.post(f'/api/sessions/{sid}/messages', json={
            'question': '从网上找两篇相关论文并导入', 'online_enabled': True}).json()
        try:
            assert started.wait(3)
            live = workspace.live_jobs[job['id']]
            snapshot = live.snapshot()
            assert '2 篇' in snapshot['acknowledgement'] and 'arXiv' in snapshot['acknowledgement']
            assert snapshot['progress'][-1]['message'] == '正在连接 arXiv 并检索论文'
            assert not workspace.literature.downloads
        finally:
            release.set()
        final = wait_web_job(client, job)
        steps = [step['message'] for step in live.snapshot()['progress']]
        expected = ['找到 3 篇候选论文', '已选择 2 篇', '正在下载第 1/2 篇', '正在解析并加入论文库',
                    '已加入 1 篇', '正在下载第 2/2 篇', '已加入 2 篇', '正在更新检索索引']
        positions = [next(i for i, text in enumerate(steps) if part in text) for part in expected]
        assert positions == sorted(positions)
        assert any('索引更新失败' in step for step in steps) is index_failure
        assert any('检索索引已更新' in step for step in steps) is not index_failure
        assert '导入结果' in final['result']['answer_html']
        assert '登录' not in ''.join(steps)
        assert len(workspace.literature.downloads) == 2


def test_offline_mode_does_not_announce_or_perform_online_search(tmp_path):
    pipeline = ResearchPipeline({'retrieval': {'corpus_dir': str(tmp_path)}}, client=model())
    events = []
    pipeline.set_event_handler(events.append)
    result = pipeline.run('去网上找两篇论文', AgentState())
    assert result.action == 'unsupported'
    assert not any(event['type'] == 'acknowledgement' for event in events)
    assert not any('arXiv' in event.get('message', '') for event in events)


def test_live_job_research_stage_snapshots_reconnect_and_isolation():
    class Request:
        disconnected = False

        async def is_disconnected(self):
            return self.disconnected

    live = LiveJob()
    live.publish({'type': 'research_stage', 'stage': 'route', 'reason': 'auto_multi_paper_comparison'})
    live.publish({'type': 'research_stage', 'stage': 'plan', 'papers': [
        {'id': 'p1', 'title': 'Paper One <script>x</script>', 'query': 'method one'},
        {'id': 'p2', 'title': 'Paper Two', 'query': 'method two'},
    ]})
    live.publish({'type': 'research_stage', 'stage': 'search', 'paper_ids': ['p1', 'p2']})
    live.publish({'type': 'research_stage', 'stage': 'reading_card', 'paper_id': 'p1',
                  'title': 'Paper One <script>x</script>', 'status': 'done',
                  'finding': 'Paper One uses reflective tokens.', 'quote': 'reflective tokens',
                  'section': 'Method', 'ms': 1420})

    mid = live.snapshot()
    assert mid['research']['route_reason'] == 'auto_multi_paper_comparison'
    assert mid['research']['stage'] == 'reading'
    assert mid['research']['papers'][0]['status'] == 'done'
    assert mid['research']['papers'][0]['finding'] == 'Paper One uses reflective tokens.'
    assert mid['research']['papers'][1]['status'] == 'reading'

    # Mutating a snapshot must not mutate internal LiveJob state.
    mid['research']['papers'][0]['finding'] = 'mutated'
    assert live.snapshot()['research']['papers'][0]['finding'] == 'Paper One uses reflective tokens.'

    live.publish({'type': 'research_stage', 'stage': 'reading_done', 'cards': [
        {'paper_id': 'p1', 'title': 'Paper One <script>x</script>', 'status': 'done',
         'finding': 'Paper One uses reflective tokens.', 'quote': 'reflective tokens', 'section': 'Method', 'ms': 1420},
        {'paper_id': 'p2', 'title': 'Paper Two', 'status': 'done',
         'finding': 'Paper Two uses self-supervised APIs.', 'quote': 'API calls', 'section': 'Abstract', 'ms': 2100},
    ]})
    live.publish({'type': 'research_stage', 'stage': 'comparison', 'text': 'p1 侧重反思，p2 侧重工具调用。'})
    live.publish({'type': 'research_stage', 'stage': 'summary', 'text': '初稿摘要', 'revised': False})
    live.publish({'type': 'research_stage', 'stage': 'review', 'approved': 3, 'total': 4, 'revising': True,
                  'paper_supported': {'p1': True, 'p2': True}, 'comparison_supported': True, 'summary_supported': False})
    rev_snap = live.snapshot()
    assert rev_snap['research']['stage'] == 'revising'
    assert rev_snap['research']['summary_supported'] is False
    assert rev_snap['research']['review'] == {'approved': 3, 'total': 4, 'revising': True}

    live.publish({'type': 'research_stage', 'stage': 'summary', 'text': '修订后摘要', 'revised': True})
    live.publish({'type': 'research_stage', 'stage': 'review', 'approved': 4, 'total': 4, 'revising': False,
                  'paper_supported': {'p1': True, 'p2': True}, 'comparison_supported': True, 'summary_supported': True})

    async def verify_reconnect():
        events = job_events(Request(), live, lambda: {'status': 'completed'})
        payload = await anext(events)
        assert 'event: snapshot' in payload
        data = json.loads(payload.split('data: ', 1)[1])
        assert data['research']['stage'] == 'done'
        assert data['research']['summary'] == '修订后摘要'
        assert data['research']['summary_revised'] is True
        assert data['research']['summary_supported'] is True
        assert len(data['research']['papers']) == 2
        await events.aclose()

    asyncio.run(verify_reconnect())

    with pytest.raises(ValueError):
        live.publish({'type': 'research_stage', 'stage': 'nonexistent'})


def test_multi_agent_streams_cards_incrementally_before_review(monkeypatch, tmp_path):
    from pipeline import research

    monkeypatch.setenv('PAPERAGENT_NLI', 'off')

    class TwoPaperLibrary:
        chunks = {
            p: dict(paper_id=p, title=f'Paper {p}', chunk_id=p, section='Method',
                    text=f'Paper {p} requires a handful of demonstrations for each API.')
            for p in ('one', 'two')
        }

        def search(self, query, **kwargs):
            return [self.chunks[kwargs['filters']['paper_ids'][0]]]

    first_card_ready = threading.Event()
    release_second = threading.Event()
    review_entered = threading.Event()
    release_review = threading.Event()

    def staged_model(role, task, data, output):
        if role == 'Planner':
            return dict(papers=[dict(id='one', query='demo one'), dict(id='two', query='demo two')])
        if role == 'Reading':
            if data['paper'] == 'two':
                assert release_second.wait(5)
                return dict(index=0, finding='论文 two 需要少量示例')
            return dict(index=0, finding='论文 one 需要少量示例')
        if role == 'Comparison':
            return dict(text='one 和 two 均需要少量示例。')
        if role == 'Writer':
            return dict(text='两篇论文均依赖少量示例完成任务。')
        if role == 'Reviewer':
            review_entered.set()
            assert release_review.wait(5)
            return {k: dict(supported=True, reason='原文有明文依据') for k in data}
        raise AssertionError(f'Unexpected role: {role}')

    monkeypatch.setattr(research, 'ollama', staged_model)
    config = {'model': 'deepseek-flash', 'retrieval': {'corpus_dir': str(tmp_path / 'corpus')}}

    def factory(cfg):
        return ResearchPipeline(cfg, client=standard_client(), searcher=TwoPaperLibrary())

    app = create_app(config, tmp_path / 'workspace', pipeline_factory=factory)
    with TestClient(app, headers=WEB_HEADERS) as client:
        sid = client.post('/api/sessions').json()['id']
        job = client.post(f'/api/sessions/{sid}/messages', json={'question': '/research 比较 one 和 two'}).json()
        try:
            # Wait until paper "one" card arrives while paper "two" is still blocked.
            for _ in range(200):
                live = app.state.workspace.live_jobs.get(job['id'])
                snap = live.snapshot() if live else None
                papers = (snap or {}).get('research', {}).get('papers', []) if snap and snap.get('research') else []
                p1 = next((p for p in papers if p['id'] == 'one'), None)
                if p1 and p1['status'] == 'done':
                    first_card_ready.set()
                    break
                threading.Event().wait(0.02)
            assert first_card_ready.is_set(), 'First reading card did not stream before second paper finished'
            snap = app.state.workspace.live_jobs[job['id']].snapshot()
            p1 = next(p for p in snap['research']['papers'] if p['id'] == 'one')
            p2 = next(p for p in snap['research']['papers'] if p['id'] == 'two')
            assert p1['finding'] == '论文 one 需要少量示例'
            assert p2['status'] == 'reading'
            assert snap['research']['comparison'] == ''
            assert snap['research']['summary'] == ''

            # Release paper "two" and inspect snapshot once Reviewer starts (before approval finishes).
            release_second.set()
            assert review_entered.wait(5)
            pre_review = app.state.workspace.live_jobs[job['id']].snapshot()['research']
            assert all(p['status'] == 'done' for p in pre_review['papers'])
            assert pre_review['comparison'] == 'one 和 two 均需要少量示例。'
            assert pre_review['summary'] == '两篇论文均依赖少量示例完成任务。'
            assert pre_review['summary_supported'] is None
            assert pre_review['review'] is None
        finally:
            release_second.set()
            release_review.set()

        final = wait_web_job(client, job)
        assert final['status'] == 'completed', final
        assert 'data-reference="1"' in final['result']['answer_html']
        assert 'data-reference="2"' in final['result']['answer_html']
        assert job['id'] not in app.state.workspace.live_jobs


def test_frontend_research_renderer_avoids_innerhtml():
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / 'web' / 'static' / 'app.js').read_text(encoding='utf-8')
    start = source.index('function renderLiveResearch(')
    end = source.index('function showLiveSnapshot(')
    body = source[start:end]
    assert 'research-stepper' in body and 'research-paper-card' in body
    assert 'innerHTML' not in body
