"""Browser smoke test of restored UI, without model execution or external publication."""
import json,sys,threading,time,tempfile,subprocess,urllib.request,os
os.environ["REPORT_PREVIEW_STGAT_REPLAY_AS_OF"]="2026-11-23"
from pathlib import Path
from unittest.mock import patch
from werkzeug.serving import make_server
from werkzeug.wrappers import Response
import websocket
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
with patch.object(threading.Thread,'start',return_value=None):
    import app as legacy
legacy.health_monitor=None
out=ROOT/'research/benchmarks/stgat_temporal_refinement_20261206/recovery_original_application'
blocked=set()
with legacy.app.test_client() as c:
    r=c.get('/api/risk?region=fortaleza')
    assert r.status_code==200,r.status_code
    assert len(r.get_json()['data'])==121
print('CHROME_REPLAY_READY',flush=True)
allowed={'/api/risk','/api/polygons','/','/connections','/memoria','/api/model-update-status','/api/agent/calibration-status','/api/export_static_snapshot/status'}
def isolated(environ,start_response):
    path=environ.get('PATH_INFO','')
    if path in allowed or path.startswith('/static/'):
        return legacy.app(environ,start_response)
    blocked.add(path)
    return Response(json.dumps({'error':'isolated browser test: data endpoint not exercised'}),status=503,content_type='application/json')(environ,start_response)
server=make_server('127.0.0.1',0,isolated,threaded=True)
thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
url='http://127.0.0.1:'+str(server.server_port)
chrome=Path(r'C:\Program Files\Google\Chrome\Application\chrome.exe')
assert chrome.is_file()
def browser_request(ws,method,params=None):
    global seq
    seq+=1;key=seq
    ws.send(json.dumps(dict(id=key,method=method,params=params or {})))
    while True:
        msg=json.loads(ws.recv())
        if msg.get('id')==key:
            if 'error' in msg:raise RuntimeError(msg['error'])
            return msg.get('result',{})
seq=0;process=None;ws=None
try:
    with tempfile.TemporaryDirectory(prefix='report-preview-ui-') as temp:
        process=subprocess.Popen([str(chrome),'--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check','--disable-background-networking','--remote-debugging-port=0','--remote-allow-origins=*','--user-data-dir='+temp,'--window-size=1440,1000','about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        port_file=Path(temp)/'DevToolsActivePort'
        for _ in range(100):
            if port_file.exists():break
            time.sleep(.1)
        port=port_file.read_text().splitlines()[0]
        tabs=json.load(urllib.request.urlopen('http://127.0.0.1:'+port+'/json/list',timeout=5))
        ws=websocket.create_connection(tabs[0]['webSocketDebuggerUrl'],timeout=20,suppress_origin=True)
        browser_request(ws,'Page.enable')
        browser_request(ws,'Runtime.enable')
        browser_request(ws,'Page.navigate',{'url':url+'/'})
        expr="""JSON.stringify({ready:document.readyState,title:document.title,map:!!document.querySelector('#map'),leaflet:typeof L!=='undefined',initialized:!!document.querySelector('#map.leaflet-container'),panes:document.querySelectorAll('#map .leaflet-pane').length,search:!!document.querySelector('#map-search-input'),region:!!document.querySelector('#region-filter'),replay:document.body.innerText.includes('ST-GAT + RL'),overlay:getComputedStyle(document.querySelector('#loading-overlay')).display,rows:typeof riskDataGlobal==='undefined'?0:(riskDataGlobal||[]).length,polygons:typeof geojsonLayer==='undefined'||!geojsonLayer?0:geojsonLayer.getLayers().length,cards:['high-risk-count','medium-risk-count','low-risk-count'].map(id=>document.getElementById(id)?.innerText),horizon:document.querySelector('#horizon-info')?.innerText||'',width:document.querySelector('#map')?.getBoundingClientRect().width||0,height:document.querySelector('#map')?.getBoundingClientRect().height||0})"""
        state={}
        for _ in range(120):
            r=browser_request(ws,'Runtime.evaluate',{'expression':expr,'returnByValue':True})
            val=r.get('result',{}).get('value')
            if val:state=json.loads(val)
            if state.get('initialized') and state.get('ready')=='complete' and state.get('overlay')=='none' and state.get('rows')==121 and state.get('polygons',0)>0:break
            time.sleep(.5)
        print('BROWSER_STATE',json.dumps(state,ensure_ascii=True),flush=True)
        assert state.get('map') and state.get('search') and state.get('region') and state.get('replay'),state
        assert state.get('width',0)>0 and state.get('height',0)>0,state
        assert state.get('overlay')=='none' and state.get('rows')==121 and state.get('polygons',0)>0,state
        import base64
        shot=browser_request(ws,'Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})
        (out/'stgat_replay_chrome.png').write_bytes(base64.b64decode(shot['data']))
        status='map_rendered_with_replay_data'
        result=dict(status=status,browser='Chrome headless',page=state,blocked_data_endpoints=len(blocked),model_started=True,external_publication=False,screenshot='stgat_replay_chrome.png')
        (out/'STGAT_REPLAY_BROWSER_VALIDATION.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('BROWSER_SMOKE_DONE',json.dumps(result,ensure_ascii=True),flush=True)
        ws.close();ws=None
        process.terminate();process.wait(timeout=10);process=None
finally:
    if ws:ws.close()
    if process:
        process.kill();process.wait()
    server.shutdown()

