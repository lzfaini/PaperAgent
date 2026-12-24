import os
import stat
import start
import config
import providers


def test_bailian_key_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(start, 'ROOT', tmp_path)
    monkeypatch.setattr(config, 'CONFIG_FILE', tmp_path / 'missing.json')
    monkeypatch.setattr(start.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(start.getpass, 'getpass', lambda prompt: 'offline-test')
    monkeypatch.setattr(os, 'environ', {})
    path = tmp_path / '.env'
    path.write_text('DEEPSEEK_API_KEY=old-test\n')
    model = 'qwen/qwen3.8-max'
    start.configure_key(model)
    os.environ.clear()
    cfg = config.load_config()
    assert providers.get_api_key('deepseek', cfg) == 'old-test'
    assert providers.get_api_key(providers.detect_provider(model), cfg) == 'offline-test'
    assert providers.bare_model(model) == 'qwen3.8-max'
    if os.name != 'nt':
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
