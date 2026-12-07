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
# Exercise the existing Flask data endpoints with local project data.
fixture_paths={'/api/visible_micronodes','/api/micronodes','/api/cvli_points','/api/street_foci'}
fixture_requests=[]
real_responses={}
# Use the existing on-disk micronode exports, without regenerating them.
legacy._MICRONODE_EXPORT_BUILT_AT=legacy.datetime.now()
with legacy.app.test_client() as c:
    for path,query in [
        ('/api/visible_micronodes','region=fortaleza'),
        ('/api/micronodes',''),
        ('/api/cvli_points','days=90&region=fortaleza'),
        ('/api/street_foci','region=fortaleza&shape=hex&min_points=1&limit=100')]:
        r=c.get(path+('?' +query if query else ''))
        payload=r.get_json(silent=True)
        n=len(payload.get('features',[])) if isinstance(payload,dict) else 0
        print('REAL_ENDPOINT',path,r.status_code,'features',n,flush=True)
        real_responses[(path,query)]=(r.data,r.status_code,r.content_type)
        fixture_requests.append({'path':path,'status':r.status_code,'features':n})
def isolated(environ,start_response):
    path=environ.get('PATH_INFO','')
    if path in fixture_paths:
        key=(path,environ.get('QUERY_STRING',''))
        if key in real_responses:
            data,status,content_type=real_responses[key]
            return Response(data,status=status,content_type=content_type)(environ,start_response)
        return legacy.app(environ,start_response)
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
        if msg.get('method')=='Runtime.exceptionThrown':exceptions.append(msg['params']['exceptionDetails'].get('text','Exception'))
        if msg.get('id')==key:
            if 'error' in msg:raise RuntimeError(msg['error'])
            return msg.get('result',{})
seq=0;process=None;ws=None
exceptions=[]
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
        ids={'toggle-visible-micronodes':'visibleMicronodesLayer','toggle-micronodes-kml':'micronodesLayer','toggle-cvli-points-90d':'cvliPoints90dLayer','toggle-all-streets':'allStreetsLayer'}
        def js(expr):
            r=browser_request(ws,'Runtime.evaluate',{'expression':expr,'returnByValue':True})
            if 'exceptionDetails' in r:raise RuntimeError(r['exceptionDetails'].get('text','JS error'))
            return r.get('result',{}).get('value')
        def status(id,layer):
            return json.loads(js("JSON.stringify({checked:document.getElementById("+json.dumps(id)+").checked,shown:map.hasLayer("+layer+"),count:"+layer+".getLayers().filter(x=>map.hasLayer(x)).length,macro:map.hasLayer(geojsonLayer)})"))
        def click(id):
            js("document.getElementById("+json.dumps(id)+").click()")
        def wait(id,layer,desired):
            for _ in range(100):
                r=status(id,layer)
                if r['checked']==desired and r['shown']==desired and (r['count']>0 if desired else r['count']==0):
                    return r
                time.sleep(.15)
            return r
        checks={}
        for id,layer in ids.items():
            initial=status(id,layer)
            if initial['checked']:click(id);wait(id,layer,False)
            click(id);on=wait(id,layer,True)
            click(id);off=wait(id,layer,False)
            ok=on['checked'] and on['shown'] and on['count']>0 and not off['checked'] and not off['shown'] and off['count']==0
            if id=='toggle-all-streets':ok=ok and not on['macro'] and off['macro']
            checks[id]=dict(on=on,off=off,passed=ok)
            print('CHECKBOX',id,json.dumps(checks[id]),flush=True)
        for id,layer in ids.items():click(id);wait(id,layer,True)
        combo={id:status(id,layer) for id,layer in ids.items()}
        for id,layer in reversed(list(ids.items())):click(id);wait(id,layer,False)
        restored={id:status(id,layer) for id,layer in ids.items()}
        combo_ok=all(v['checked'] and v['shown'] and v['count']>0 for v in combo.values())
        restored_ok=all(not v['checked'] and not v['shown'] and v['count']==0 and v['macro'] for v in restored.values())
        summary=dict(checks=checks,combination=combo,combination_passed=combo_ok,restored=restored,restored_passed=restored_ok,exceptions=exceptions,fixture_requests=fixture_requests,fixture_only=False,real_local_endpoints=True)
        (out/'STGAT_SIDEBAR_REAL_CHECKBOX_VALIDATION.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print('SIDEBAR_RESULT',json.dumps(summary),flush=True)
        assert all(v['passed'] for v in checks.values()) and combo_ok and restored_ok and not exceptions, 'sidebar checks failed'
        import base64
        shot=browser_request(ws,'Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})
        (out/'stgat_sidebar_real_chrome.png').write_bytes(base64.b64decode(shot['data']))
        status='map_rendered_with_replay_data'
        result=dict(status=status,browser='Chrome headless',page=state,blocked_data_endpoints=len(blocked),model_started=True,external_publication=False,screenshot='stgat_sidebar_real_chrome.png')
        (out/'STGAT_SIDEBAR_REAL_BROWSER_VALIDATION.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('BROWSER_SMOKE_DONE',json.dumps(result,ensure_ascii=True),flush=True)
        ws.close();ws=None
        process.terminate();process.wait(timeout=10);process=None
finally:
    if ws:ws.close()
    if process:
        process.kill();process.wait()
    server.shutdown()

