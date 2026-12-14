"""Local Product Studio workbench: reviewed lettering, resumable scene export.
Launch with no arguments for GUI; --run JOB.json executes a validated local job.
No network calls, no shell command expansion, no automatic audio/asset upload.
"""
import argparse, json, os, sys, tempfile, subprocess
from pathlib import Path
from types import SimpleNamespace
from studio_product_shot_update import check_clock, digest, probe, update_shots

FIELDS=('captures','base','output','art','soundtrack','hires','clock','cache','sans','serif')


def load_job(path):
    path=Path(path)
    if path.stat().st_size>65536:raise ValueError('job manifest too large')
    raw=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(raw,dict) or set(raw)!=set(FIELDS)|{'version','shots','base_sha','native_limit','lettering','require_gpu'} or type(raw['version'])!=int or raw['version']!=1:raise ValueError('invalid job schema')
    if any(not isinstance(raw[k],str) or not raw[k].strip() for k in FIELDS):raise ValueError('all local paths required')
    out={**raw}
    for k in FIELDS:out[k]=(path.parent/raw[k]).resolve()
    if type(raw['lettering'])!=bool or type(raw['require_gpu'])!=bool or type(raw['native_limit'])!=int or raw['native_limit'] not in (960,1280,1920,3840):raise ValueError('invalid quality settings')
    for k in ('base','art','soundtrack','hires','clock','sans','serif'):
        if not out[k].is_file():raise ValueError(f'missing input: {k}')
    if not out['captures'].is_dir() or out['output'].suffix.lower()!='.mp4':raise ValueError('invalid capture folder or output')
    if out['output'].exists():raise FileExistsError(out['output'])
    if out['output'] in [out[k] for k in FIELDS if k!='output']:raise ValueError('output aliases input')
    if raw['base_sha']!=digest(out['base']):raise ValueError('base film digest mismatch')
    v,a=probe(out['base'],'ffprobe');w,h,n=int(v['width']),int(v['height']),int(v['nb_read_frames'])
    if n!=720 or v['avg_frame_rate']!='24/1' or (w,h) not in ((960,540),(1920,1080),(540,960),(1080,1920)):raise ValueError('unsupported base film clock or canvas')
    clock=check_clock(json.loads(out['clock'].read_text()),n);shots=raw['shots']
    if not isinstance(shots,list) or not shots or any(type(s)!=int or not 0<=s<len(clock) for s in shots) or len(set(shots))!=len(shots):raise ValueError('invalid shot selection')
    return SimpleNamespace(**out,w=w,h=h,n=n,shot_clock=clock)


def classify_gpu(caps):
    # Unknown and software renderers are never advertised as physical GPU proof.
    s=str(caps.get('driver','')).lower();software=('llvmpipe','softpipe','swiftshader','software','gdi generic','swrast','lavapipe','mesa offscreen')
    if any(x in s for x in software):return 'software'
    if any(x in s for x in ('nvidia','geforce','quadro','radeon','amd','intel','apple')):return 'hardware-reported'
    return 'unknown'


def execute(job):
    from studio_product_optics import OpticsDirector
    from studio_product_optics_export import FastTurnedMetal, FrameCache, render_identity
    from studio_product_chronicle import opening_audio
    from studio_product_lettering import install_lettering
    from PIL import ImageFont
    with tempfile.TemporaryDirectory() as td:
        events,_,_=opening_audio(job.soundtrack,Path(td)/'opening.wav')
        d=OpticsDirector(job.captures,job.w,job.h,art=job.art,events=events,native_limit=job.native_limit,hires=job.hires)
        try:
            if check_clock(d.clock,job.n)!=job.shot_clock:raise ValueError('soundtrack and base shot clocks differ')
            caps=d.module_mesh.capabilities();backend=classify_gpu(caps)
            if job.require_gpu and backend!='hardware-reported':raise RuntimeError(f'physical GPU requested; renderer reports {backend}')
            print(json.dumps({'graphics':caps,'classification':backend}),flush=True)
            d.module_mesh.turned=FastTurnedMetal();d.module_mesh.view_key=None
            if job.lettering:
                report=install_lettering(d.module_mesh,d.hires,d.rgb,[job.sans],[job.serif],scale=2,min_score=.48)
                print(json.dumps({'lettering':report}),flush=True)
            identity=render_identity(job.base,job.shot_clock,job.shots,job.captures,job.art,job.hires,job.soundtrack,job.native_limit,d)
            # Font input is now part of the cache identity; do not reuse old labels.
            identity['header_fonts']=[digest(job.sans),digest(job.serif)];identity['lettering']=job.lettering
            # Existing editorial title fonts are included too, when their paths are available.
            editorial=[]
            for name in (d.head_font,d.small_font,'DejaVuSans.ttf','DejaVuSansCondensed-Bold.ttf','DejaVuSans-Bold.ttf'):
                try:
                    font=ImageFont.truetype(name,20);path=Path(font.path)
                    editorial.append((str(name),digest(path)))
                except (OSError,AttributeError,TypeError):editorial.append((str(name),'unavailable'))
            identity['editorial_fonts']=editorial
            cache=FrameCache(job.cache,identity,job.w,job.h,job.n)
            total=sum(job.shot_clock[s][1]-job.shot_clock[s][0] for s in job.shots);done=0
            for shot in job.shots:
                for i in range(*job.shot_clock[shot]):
                    cache.get(i,d.render);done+=1
                    print(json.dumps({'done':done,'total':total,'shot':shot,'rendered':cache.misses,'reused':cache.hits}),flush=True)
            proxy=SimpleNamespace(w=job.w,h=job.h,fps=d.fps,edges=d.edges,clock=d.clock,render=lambda i:cache.get(i,d.render))
            update_shots(proxy,job.base,job.output,base_sha=job.base_sha,base_clock=job.shot_clock,shots=job.shots)
            print(json.dumps({'output':str(job.output),'verified_frames':job.n,'duration':job.n/d.fps}),flush=True)
        finally:d.close()


def launch(initial_job=None):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    import queue, threading
    root=tk.Tk();root.title('Skell Motion | Product Studio');root.geometry('980x760');root.minsize(820,650);root.configure(bg='#101714')
    style=ttk.Style(root);style.theme_use('clam');style.configure('.',background='#101714',foreground='#d9e4d9',fieldbackground='#1c2822');style.configure('TEntry',fieldbackground='#1c2822',foreground='#e4eee5',insertcolor='#d9e4d9');style.configure('TLabel',background='#101714',foreground='#d9e4d9');style.configure('TFrame',background='#101714');style.configure('TButton',padding=7,background='#26382d',foreground='#d9e4d9',bordercolor='#3e5949');style.map('TButton',foreground=[('disabled','#75857a')],background=[('disabled','#243029'),('active','#385644')]);style.configure('TCombobox',fieldbackground='#1c2822',foreground='#e4eee5',background='#26382d');style.map('TCombobox',fieldbackground=[('readonly','#1c2822')],foreground=[('readonly','#e4eee5')]);style.configure('Accent.TButton',background='#28704c',foreground='white');style.map('Accent.TButton',background=[('active','#388a60'),('disabled','#243029')]);style.configure('TCheckbutton',background='#101714');style.configure('Horizontal.TProgressbar',background='#68bb87',troughcolor='#26312b')
    frame=ttk.Frame(root,padding=18);frame.pack(fill='both',expand=True);frame.columnconfigure(1,weight=1)
    ttk.Label(frame,text='PRODUCT STUDIO',font=('Sans',24,'bold')).grid(row=0,column=0,columnspan=3,sticky='w');ttk.Label(frame,text='Resumable local production  /  approved capture assets',font=('Sans',10)).grid(row=1,column=0,columnspan=3,sticky='w',pady=(0,12))
    variables={k:tk.StringVar() for k in FIELDS}; loaded_base=None; loaded_sha=None; labels={'captures':'Quick4 capture folder','base':'Approved base film','output':'New MP4 output','art':'Original knob artwork','soundtrack':'Original soundtrack','hires':'150% native capture','clock':'Approved shot clock','cache':'Frame cache folder','sans':'Brand font','serif':'Title font'}
    def choose(k):
        if k in ('captures','cache'):p=filedialog.askdirectory()
        elif k=='output':p=filedialog.asksaveasfilename(defaultextension='.mp4',filetypes=[('MP4','*.mp4')])
        else:p=filedialog.askopenfilename()
        if p:variables[k].set(p)
    for r,k in enumerate(FIELDS,2):
        tk.Label(frame,text=labels[k],fg='#d9e4d9',bg='#101714',anchor='w').grid(row=r,column=0,sticky='w',pady=3);ttk.Entry(frame,textvariable=variables[k]).grid(row=r,column=1,sticky='ew',padx=9,pady=3);ttk.Button(frame,text='Browse',command=lambda k=k:choose(k)).grid(row=r,column=2,sticky='e')
    options=ttk.Frame(frame);options.grid(row=12,column=0,columnspan=3,sticky='ew',pady=10)
    shots=tk.StringVar(value='2, 15');quality=tk.StringVar(value='960');letter=tk.BooleanVar(value=True);gpu=tk.BooleanVar(value=False)
    tk.Label(options,text='Shot indices',fg='#d9e4d9',bg='#101714').pack(side='left');ttk.Combobox(options,textvariable=shots,width=12,values=('2, 15','0, 9','3, 4, 5, 6, 7','12, 13'),state='normal').pack(side='left',padx=6);ttk.Label(options,text='Native limit').pack(side='left');ttk.Combobox(options,textvariable=quality,values=('960','1280','1920','3840'),state='readonly',width=7).pack(side='left',padx=6);ttk.Checkbutton(options,text='Independent headers',variable=letter).pack(side='left',padx=5);ttk.Checkbutton(options,text='Require GPU',variable=gpu).pack(side='left',padx=5)
    bar=ttk.Progressbar(frame,maximum=100);bar.grid(row=14,column=0,columnspan=3,sticky='ew',pady=7)
    status=tk.StringVar(value='Open an existing job or select the verified input files.');tk.Label(frame,textvariable=status,wraplength=890,fg='#d9e4d9',bg='#101714',anchor='w').grid(row=15,column=0,columnspan=3,sticky='w')
    log=tk.Text(frame,height=7,bg='#080e0b',fg='#b8cebd',insertbackground='white',font=('Monospace',9),state='disabled');log.grid(row=16,column=0,columnspan=3,sticky='nsew',pady=(8,0));frame.rowconfigure(16,weight=1)
    buttons=ttk.Frame(frame);buttons.grid(row=13,column=0,columnspan=3,sticky='ew');messages=queue.Queue();proc=None;temp=None
    def add_log(s):
        log.configure(state='normal');log.insert('end',s+'\n');log.see('end');log.configure(state='disabled')
    def form():
        v={k:variables[k].get().strip() for k in FIELDS}
        if any(not x for x in v.values()):raise ValueError('all paths are required')
        v={k:str(Path(p).resolve()) for k,p in v.items()};sha=loaded_sha if loaded_base==v['base'] else digest(v['base']);return dict(v,version=1,shots=[int(s.strip()) for s in shots.get().split(',')],base_sha=sha,native_limit=int(quality.get()),lettering=letter.get(),require_gpu=gpu.get())
    def populate(p):
        nonlocal loaded_base,loaded_sha
        j=load_job(p)
        for k in FIELDS:variables[k].set(str(getattr(j,k)))
        loaded_base,loaded_sha=str(j.base),j.base_sha
        shots.set(', '.join(map(str,j.shots)));quality.set(str(j.native_limit));letter.set(j.lettering);gpu.set(j.require_gpu);status.set('Job validated. Ready to render.')
    def open_job():
        p=filedialog.askopenfilename(filetypes=[('Product job','*.json')]);
        if not p:return
        try:populate(p)
        except Exception as e:messagebox.showerror('Invalid job',str(e))
    def save_job():
        p=filedialog.asksaveasfilename(defaultextension='.json');
        if not p:return
        try:
            with open(p,'x',encoding='utf-8') as f:json.dump(form(),f,indent=2)
            status.set('Job saved. All paths remain local.')
        except Exception as e:messagebox.showerror('Cannot save',str(e))
    def start():
        nonlocal proc,temp
        if proc is not None:return
        try:
            temp=tempfile.TemporaryDirectory();path=Path(temp.name)/'job.json';path.write_text(json.dumps(form()));load_job(path)
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--run',str(path)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=(os.name!='nt'))
            running=proc;render_btn.configure(state='disabled');cancel_btn.configure(state='normal');bar['value']=0;status.set('Rendering selected scenes…')
            def read():
                for line in running.stdout:messages.put(('line',line.rstrip()))
                messages.put(('exit',running.wait()))
            threading.Thread(target=read,daemon=True).start()
        except Exception as e:
            if temp:temp.cleanup();temp=None
            messagebox.showerror('Cannot render',str(e))
    def cancel():
        if proc is not None and proc.poll() is None:
            # Leave verified frame cache intact. Worker output is atomically published only after validation.
            if os.name=='nt':subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True)
            else:
                import signal
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
            status.set('Cancel requested. Completed frames are reusable.')
    def poll():
        nonlocal proc,temp
        try:
            while True:
                kind,value=messages.get_nowait()
                if kind=='line':
                    try:data=json.loads(value)
                    except ValueError:data={}
                    if 'done' in data:bar['value']=100*data['done']/data['total'];status.set(f"Shot {data['shot']}: {data['done']}/{data['total']} frames  |  reused {data['reused']}")
                    else:add_log(value)
                else:
                    status.set('Verified export complete.' if value==0 else f'Render stopped (exit {value}); cache retained. See log.');proc=None;render_btn.configure(state='normal');cancel_btn.configure(state='disabled')
                    if temp:temp.cleanup();temp=None
        except queue.Empty:pass
        root.after(100,poll)
    tk.Button(buttons,text='Open job',command=open_job,bg='#26382d',fg='#e4eee5',activebackground='#385644',activeforeground='white',relief='flat',padx=13,pady=7).pack(side='left');tk.Button(buttons,text='Save job',command=save_job,bg='#26382d',fg='#e4eee5',activebackground='#385644',activeforeground='white',relief='flat',padx=13,pady=7).pack(side='left',padx=8);render_btn=ttk.Button(buttons,text='Render selected scenes',style='Accent.TButton',command=start);render_btn.pack(side='right');cancel_btn=ttk.Button(buttons,text='Cancel',command=cancel,state='disabled');cancel_btn.pack(side='right',padx=8)
    def close():
        if proc is not None:
            if not messagebox.askyesno('Render running','Cancel this render and close?'):return
            cancel()
        root.destroy()
    root.protocol('WM_DELETE_WINDOW',close);root.after(100,poll)
    if initial_job is not None:populate(initial_job)
    root.mainloop()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path);p.add_argument('--validate',type=Path);p.add_argument('--job',type=Path,help='Open an existing job in the graphical workbench');a=p.parse_args()
    if a.run:execute(load_job(a.run))
    elif a.validate:
        j=load_job(a.validate);print(json.dumps({'valid':True,'frames':j.n,'shots':j.shots,'size':[j.w,j.h]}))
    else:launch(a.job)
