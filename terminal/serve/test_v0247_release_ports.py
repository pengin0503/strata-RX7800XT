"""v0.2.47 backports: real Python service, HTTP, reader pipes & local binary resolution; no GPU or weights required."""
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from serve import frontend, server
from serve.test_vision_elastic import ElasticVision
from serve.test_vram import VramEngine
from strata_control import hy4_flash

ROOT = Path(__file__).parent
PIC = {'role':'user','content':[{'type':'image','source':'stub.png'}]}


def service(vision=None):
    tok = server.ByteTokenizer()
    engine = VramEngine(tok) if vision else server.MockEngine(tok, "ok")
    engine.loaded = True
    svc = server.Service(engine, tok, frontend.ChatTemplate(ROOT / 'chat_template.jinja'), vision=vision)
    svc.free_vram_mib = lambda: None
    return svc


def test_reserve_is_released_each_image_turn_without_restarting_encoder(tmp_path):
    v = ElasticVision(tmp_path)
    v.immediate_release = True
    v.gpu_unloaded = False
    v.unload_gpu = lambda: setattr(v, 'gpu_unloaded', True)
    n = []
    def reload():
        n.append(1)
        v.gpu_unloaded = False
    v.reload_gpu = reload
    svc = service(v)
    svc.engine.spawn = ('strata', ['--vram-reserve-mib','700'])
    try:
        for _ in range(2):
            svc.prepare([PIC], None, {})
            assert v.gpu_unloaded and not svc.vision_held
        assert v.starts == 1 and n == [1]
        assert svc.engine.calls == [2748, 700, 2748, 700]
        v.encode = mock.Mock(side_effect=ValueError('failed picture'))
        with pytest.raises(ValueError, match='failed picture'):
            svc.prepare([PIC], None, {})
        assert v.gpu_unloaded and not svc.vision_held and svc.engine.calls[-2:] == [2748, 700]
    finally:
        if path := getattr(svc.embeddings, 'path', None):
            path.unlink(missing_ok=True)


def test_start_failure_restores_opt_in_borrow(tmp_path):
    v = ElasticVision(tmp_path)
    v.immediate_release = True
    v.restart = mock.Mock(side_effect=RuntimeError('OOM'))
    svc = service(v)
    with pytest.raises(server.EngineDied, match='OOM'):
        svc.prepare([PIC], None, {})
    assert not svc.vision_held and svc.engine.calls == [2048, 0]


def test_warm_own_reader_actual_pipe_and_fallback(tmp_path):
    exe = tmp_path/'reader'
    exe.write_text('#!' + sys.executable + '\n' +
                   'import sys\nprint("READY 2048 own", flush=True)\nfor line in sys.stdin:\n'
                   ' if line.strip()=="QUIT": break\n'
                   ' print({"UNLOAD":"OK unloaded","RELOAD":"OK reloaded 3"}.get(line.strip(),"ERR"), flush=True)\n')
    exe.chmod(0o700)
    v = server.Vision({'exe':str(exe),'mmproj':'unused','model':'unused','gpu':True,
                       'elastic':True,'release_after_encode':True}, lazy=True)
    try:
        v.restart()
        pid = v.proc.pid
        assert v.unload_gpu() and v.alive() and v.gpu_unloaded
        assert v.reload_gpu() and v.alive() and not v.gpu_unloaded and v.proc.pid == pid
        # An earlier reader doesn't implement UNLOAD: close it instead of pretending its VRAM was returned.
        v.reader = None
        assert v.unload_gpu() and not v.alive()
    finally:
        v.unload()
        v.dir.rmdir()


def test_headroom_scales_with_real_projector_budget_and_honors_overrides(tmp_path):
    proj = tmp_path/'projector.gguf'
    # Sparse temp file; no weights are read and only metadata is needed.
    with proj.open('wb') as f: f.truncate(870 << 20)
    cfg = dict(mmproj=str(proj), elastic=True, release_after_encode=True)
    assert server.Vision.elastic_ask_mib(cfg, 1024) == 1537
    assert server.Vision.elastic_ask_mib(cfg, 0) > server.Vision.elastic_ask_mib(cfg, 1024)
    assert server.Vision.elastic_ask_mib(dict(cfg, elastic_mib=2000), 100) == 2000
    assert server.Vision.elastic_ask_mib(dict(cfg, release_after_encode=False), 1024) == 2048


def test_queue_metrics_bound_and_thread_cleanup():
    svc = service()
    httpd = server.serve(svc, port=0)
    base = 'http://127.0.0.1:' + str(httpd.server_address[1])
    def metrics():
        with urllib.request.urlopen(base+'/metrics', timeout=5) as f: return json.load(f)
    def post():
        data = {'messages':[{'role':'user','content':'do not expose this in the client hint'}],
                'max_tokens':8, 'prompt_cache_key':'do-not-expose-this-session'}
        req = urllib.request.Request(base+'/v1/chat/completions', json.dumps(data).encode(),
                                     {'Content-Type':'application/json', 'User-Agent':'codex-cli private-argument'})
        with urllib.request.urlopen(req, timeout=5) as f:
            assert f.status == 200
    try:
        post()
        assert not any('caller' in item for item in metrics()['requests'])
        svc.caller_detail = True
        with svc.fifo:
            failures = []
            def submit():
                try: post()
                except BaseException as exc: failures.append(exc)
            thread = threading.Thread(target=submit)
            thread.start()
            deadline = time.monotonic()+3
            while time.monotonic() < deadline:
                q = metrics()['live']['queue']
                if q: break
                time.sleep(.01)
            assert len(q) == 1
            caller = q[0]['caller']
            assert caller['client'] == 'Codex' and len(caller['thread']) == 24
            assert set(caller) == {'client','thread','dialect'} and 'private' not in str(caller)
        thread.join(6)
        assert not thread.is_alive() and not failures
        m = metrics()
        assert m['live']['queue'] == [] and m['requests'][0]['caller'] == caller
        with svc.status_lock:
            svc.terminal_requests.update({f'queued{i}':dict(id=i, state='queued', queued_at=time.time(),
                                                              prompt_tokens=12) for i in range(52)})
        m = metrics()['live']
        assert len(m['queue']) == 50 and m['queue_omitted'] == 2
        assert [row['id'] for row in m['queue']] == list(range(50))
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_sibling_binary_requires_gguf_support_not_just_its_name(tmp_path):
    from serve.server_parts import http_api
    primary, sib = tmp_path/'strata-hy4', tmp_path/'strata-hy4-gguf'
    primary.write_bytes(b'SQ'); primary.chmod(0o700)
    sib.write_bytes(b'not GGUF'); sib.chmod(0o700)
    with mock.patch.object(http_api.engine_component, 'expand', return_value=str(primary)):
        assert http_api._component_exe('component:strata-engine',{'arch':'hy4-flash'}) == str(primary)
        sib.write_bytes(b'HY4_FLASH_EXPERT_HOST mode=')
        assert http_api._component_exe('component:strata-engine',{'arch':'hy4-flash'}) == str(sib)
        assert http_api._component_exe('component:strata-engine',{'arch':'hy4'}) == str(primary)
    s = SimpleNamespace(engine_path=str(primary))
    assert hy4_flash.find_engine(s, tmp_path) == primary  # honor an explicit override


def test_amd_vram_never_uses_nvidia_ordinal_zero():
    amd = {'vendor':'amd','vram_gb':16,'driver':'amdgpu','index':0, 'free_vram_gb':4.5}
    with mock.patch.object(hy4_flash.subprocess, 'Popen', side_effect=AssertionError('queried NVML!')):
        assert hy4_flash.available_vram_gib(amd) == 4.5


def test_optional_warm_keep_refuses_ambiguous_heterogeneous_layout(tmp_path):
    v = ElasticVision(tmp_path)
    v.immediate_release = v.keep_if_fits = v.up = True
    v.gpu_unloaded = False
    v.unload_gpu = mock.Mock()
    svc = service(v)
    svc.vision_full_experts = True
    svc.free_vram_mib = lambda: 10000
    svc.gpu_indices = [0]
    svc._vision_post_encode()
    v.unload_gpu.assert_not_called()
    svc.gpu_indices = [0, 1]
    svc._vision_post_encode()
    v.unload_gpu.assert_called_once()


def test_no_drafter_oom_retry_respects_explicit_cli_override():
    cfg = {"arch":"qwen4", "backend":"hip", "args":["--native","model.gguf","--mtp","draft"],
           "gpu":[0], "drafting":"auto", "mtp":True}
    assert server.nodraft_retry_args(cfg, "strata") == ["--native","model.gguf"]
    assert server.nodraft_retry_args(cfg, "strata", ["--mtp", "user-drafter"]) is None
    assert server.nodraft_retry_args(cfg, "strata", ["--dflash2=user.gguf"]) is None
    assert cfg["mtp"] is True
