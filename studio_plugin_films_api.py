"""First-class local Skell Motion plugin-film routes. No arbitrary binary paths.
The operator registers compatible Quick4 adapters in a trusted local file.
"""
import os,re,time,uuid,shutil,json,threading
from pathlib import Path
from fastapi import APIRouter,HTTPException,UploadFile,File,Form,Request
from fastapi.responses import FileResponse


def build_router(*,data,save_upload,register_job,executor,jobs,job_lock,fail_job,check_cancel):
    router=APIRouter(prefix='/api/plugin-films',tags=['plugin films'])
    root=Path(data)/'plugin-films'; registration_lock=threading.Lock()
    allowed={'.mp3','.wav','.flac','.m4a','.aac','.ogg','.opus','.mp4'}
    def local(request):
        # Never expose a local plugin/renderer execution surface on hosted builds.
        if os.environ.get('LYRICFORGE_REQUIRE_AUTH')=='1' or request.client is None or request.client.host not in ('127.0.0.1','::1','testclient'):
            raise HTTPException(403,'Native plugin production is local desktop only')
        origin=request.headers.get('origin')
        if origin:
            from urllib.parse import urlsplit
            p=urlsplit(origin)
            if p.scheme not in ('http','https') or p.netloc.lower()!=request.headers.get('host','').lower():raise HTTPException(403,'Cross-site request denied')
    def configured():
        from studio_plugin_films import registry
        try:
            path=os.environ.get('SKELL_MOTION_PLUGIN_ADAPTERS') or (Path(data)/'plugin-adapters.json')
            return registry(path if Path(path).is_file() else None)
        except (ValueError,OSError,TypeError,KeyError) as e:raise HTTPException(503,'Local plugin adapter registry is invalid: '+str(e)[:250])
    @router.get('/catalog')
    def catalog(request:Request):
        local(request);items=configured()
        return {'plugins':[{'id':p.id,'name':p.name,'performances':[{'effect':x.effect,'parameter':x.label} for x in p.profiles]} for p in items.values()],
                'separator_configured':bool(os.environ.get('SKELL_MOTION_SEPARATOR_MANIFEST')),
                'notice':'Install/register a trusted Quick4 adapter for each plugin. Original aligned stems or a configured Skell Separator may be used. Without them, separation is an estimate.'}
    @router.post('/create')
    async def create(request:Request,plugin:str=Form(...),song:UploadFile=File(...),stem:UploadFile|None=File(None),quality:str=Form('hd'),campaign:bool=Form(False)):
        local(request);items=configured();adapter=items.get(plugin)
        if adapter is None:raise HTTPException(400,'Select a registered plugin adapter')
        if quality not in ('hd','preview'):raise HTTPException(400,'Invalid resolution')
        ext=Path(song.filename or '').suffix.lower();stem_ext=Path(stem.filename or '').suffix.lower() if stem else ''
        if ext not in allowed or (stem and stem_ext not in allowed):raise HTTPException(400,'Select a supported audio file')
        try:adapter.validate()
        except (ValueError,OSError) as e:raise HTTPException(503,'Plugin adapter unavailable: '+str(e)[:250])
        with job_lock:
            if any(j.get('kind')=='plugin_film' and j.get('status')=='rendering' for j in jobs.values()):raise HTTPException(409,'A plugin film is already rendering')
        ident=uuid.uuid4().hex;folder=root/ident;folder.mkdir(parents=True,exist_ok=False);audio=folder/('song'+ext);voice=folder/('layer'+stem_ext) if stem else None;output=folder/'film.mp4'
        try:
            await save_upload(song,audio,limit=250*1024*1024)
            if voice:await save_upload(stem,voice,limit=250*1024*1024)
            with registration_lock:
                with job_lock:
                    if any(j.get('kind')=='plugin_film' and j.get('status')=='rendering' for j in jobs.values()):raise HTTPException(409,'A plugin film is already rendering')
                job=register_job(ident,'plugin_film',{'performanceMode':'balanced'})
        except Exception:
            shutil.rmtree(folder,ignore_errors=True);raise
        def update(stage,progress):
            check_cancel(job)
            with job_lock:jobs[job].update(stage=stage,progress=progress)
        def work():
            started=time.monotonic()
            try:
                from studio_plugin_films import create as direct
                separator=os.environ.get('SKELL_MOTION_SEPARATOR_MANIFEST') or None
                result=direct(adapter,audio,root/'cache'/plugin,output,stem=voice,separator=separator,quality=quality,cancel=lambda:check_cancel(job),progress=update,campaign=campaign)
                with job_lock:jobs[job].update(status='done',progress=100,stage='complete',url=f'/api/plugin-films/{ident}/video',report=result,elapsed_seconds=round(time.monotonic()-started,2))
            except Exception as exc:fail_job(job,exc,started)
        executor.submit(work);return {'job_id':job,'film_id':ident}
    @router.get('/{ident}/video')
    def video(ident:str,request:Request):
        local(request)
        if not re.fullmatch(r'[0-9a-f]{32}',ident):raise HTTPException(404,'Film not found')
        p=root/ident/'film.mp4';m=p.with_suffix('.mp4.json')
        if not p.is_file() or p.is_symlink() or not m.is_file() or m.is_symlink():raise HTTPException(404,'Verified film not found')
        from studio_product_performance_campaign import digest
        try:
            if json.loads(m.read_text()).get('output_sha256')!=digest(p):raise ValueError('output digest mismatch')
        except (OSError,ValueError,AttributeError):raise HTTPException(409,'Verified film integrity check failed')
        return FileResponse(p,media_type='video/mp4',filename='Skell-Motion-Plugin-Film.mp4')
    @router.get('/{ident}/campaign/{name}')
    def campaign_video(ident:str,name:str,request:Request):
        local(request)
        if not re.fullmatch(r'[0-9a-f]{32}',ident) or not re.fullmatch(r'(?:showcase|[0-9]{2}-effect)\.mp4',name):raise HTTPException(404,'Campaign film not found')
        folder=root/ident;manifest=folder/'film.mp4.json';p=folder/'campaign'/name
        if not manifest.is_file() or manifest.is_symlink() or not p.is_file() or p.is_symlink():raise HTTPException(404,'Verified campaign film not found')
        from studio_product_performance_campaign import digest
        try:
            matches=[e for e in json.loads(manifest.read_text()).get('campaign_films',[]) if e['file']==name]
            if len(matches)!=1 or matches[0]['sha256']!=digest(p):raise ValueError('output digest mismatch')
        except (OSError,ValueError,AttributeError,KeyError,TypeError):raise HTTPException(409,'Campaign integrity check failed')
        return FileResponse(p,media_type='video/mp4',filename=name)
    return router
