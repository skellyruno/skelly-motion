"""Local Product Studio campaign runner, additive to R21. No shell interpolation."""
from pathlib import Path
import os,queue,signal,subprocess,sys,threading
from studio_product_performance_campaign import renderer_manifest

def commands(source,manifest,takes,output,mode='five',quality='hd',scale=2):
    if not all(str(v).strip() for v in (source,takes,output)):raise ValueError('Select a source, capture folder and new output.')
    source,takes,output=(Path(v).expanduser().resolve() for v in (source,takes,output))
    if not source.is_file() or source.suffix.lower()!='.mp4' or output.exists() or not output.parent.is_dir() or output.suffix.lower()!='.mp4':raise ValueError('Choose an approved MP4 and a fresh MP4 output.')
    if mode not in ('five','catalog','reuse') or quality not in ('hd','preview') or type(scale)!=int or scale not in (1,2,3,4):raise ValueError('Invalid production settings.')
    script=[sys.executable,str(Path(__file__).with_name('studio_product_performance_campaign.py'))];jobs=[]
    if mode!='reuse':
        if not str(manifest).strip():raise ValueError('Trusted native renderer manifest required.')
        manifest=Path(manifest).expanduser().resolve();renderer_manifest(manifest)
        jobs.append(script+['record' if mode=='five' else 'record-catalog',str(source),str(manifest),str(takes),'--scale',str(scale)])
    elif not takes.is_dir() or not any(takes.glob('*/sealed-take.json')):raise ValueError('No sealed native performances found.')
    jobs.append(script+['export',str(source),str(takes),str(output),'--format',quality]);return jobs

def launch(initial=None,run_loop=True):
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    root=tk.Tk();root.title('Skell Motion | Performance Campaign');root.geometry('920x670');root.minsize(780,600);root.configure(bg='#141816')
    style=ttk.Style(root);style.theme_use('clam');style.configure('.',background='#141816',foreground='#e9e5d6',fieldbackground='#263129');style.configure('TEntry',fieldbackground='#263129',foreground='#e9e5d6',insertcolor='#e9e5d6');style.configure('TButton',background='#2c392f',foreground='#e9e5d6',padding=8);style.map('TButton',background=[('active','#455a45'),('disabled','#202a23')],foreground=[('disabled','#879187')]);style.configure('Accent.TButton',background='#c0ed72',foreground='#141816');style.map('Accent.TButton',background=[('active','#d0f897'),('disabled','#4c6241')]);style.configure('Horizontal.TProgressbar',background='#c0ed72',troughcolor='#263129');style.map('TCombobox',fieldbackground=[('readonly','#263129')],foreground=[('readonly','#e9e5d6')])
    body=ttk.Frame(root,padding=25);body.pack(fill='both',expand=True);body.columnconfigure(1,weight=1)
    ttk.Label(body,text='PRODUCT STUDIO',font=('Sans',26,'bold')).grid(row=0,column=0,columnspan=3,sticky='w')
    ttk.Label(body,text='PERFORMANCE CAMPAIGN  /  RECORD · SELECT · DIRECT',foreground='#c0ed72').grid(row=1,column=0,columnspan=3,sticky='w',pady=(0,18))
    values={k:tk.StringVar(value=(initial or {}).get(k,'')) for k in ('source','manifest','takes','output')};mode=tk.StringVar(value=(initial or {}).get('mode','five'));quality=tk.StringVar(value=(initial or {}).get('quality','hd'));scale=tk.StringVar(value=str((initial or {}).get('scale',2)))
    def choose(k):
        if k=='takes':v=filedialog.askdirectory()
        elif k=='output':v=filedialog.asksaveasfilename(defaultextension='.mp4',filetypes=[('MP4','*.mp4')])
        else:v=filedialog.askopenfilename(filetypes=[('Approved movie','*.mp4')] if k=='source' else [('Trusted renderer','*.json')])
        if v:values[k].set(v)
    for row,(key,title) in enumerate((('source','Approved 30s movie'),('manifest','Pinned renderer manifest'),('takes','Local capture library'),('output','New advertisement')),2):
        ttk.Label(body,text=title).grid(row=row,column=0,sticky='w',pady=6);ttk.Entry(body,textvariable=values[key]).grid(row=row,column=1,sticky='ew',padx=12);ttk.Button(body,text='Browse',command=lambda k=key:choose(k)).grid(row=row,column=2,sticky='e')
    opts=ttk.Frame(body);opts.grid(row=6,column=0,columnspan=3,sticky='w',pady=(15,5))
    for v,label in [('five','Five lead effects'),('catalog','All available catalog effects'),('reuse','Reuse verified takes')]:ttk.Radiobutton(opts,text=label,variable=mode,value=v).pack(side='left',padx=(0,14))
    opts=ttk.Frame(body);opts.grid(row=7,column=0,columnspan=3,sticky='w',pady=8);ttk.Label(opts,text='Native capture scale').pack(side='left');ttk.Combobox(opts,textvariable=scale,values=('1','2','3','4'),state='readonly',width=4).pack(side='left',padx=8);ttk.Label(opts,text='Movie').pack(side='left',padx=(15,0));ttk.Combobox(opts,textvariable=quality,values=('hd','preview'),state='readonly',width=10).pack(side='left',padx=8)
    status=tk.StringVar(value='Ready. Only complete, verified native takes are eligible for the film.');bar=ttk.Progressbar(body,mode='determinate',maximum=100,value=0);bar.grid(row=9,column=0,columnspan=3,sticky='ew',pady=(10,7));ttk.Label(body,textvariable=status,wraplength=840).grid(row=10,column=0,columnspan=3,sticky='w')
    log=tk.Text(body,height=8,bg='#0e130f',fg='#c0cfbf',font=('Monospace',10),relief='flat',state='disabled');log.grid(row=11,column=0,columnspan=3,sticky='nsew',pady=10);body.rowconfigure(11,weight=1)
    actions=ttk.Frame(body);actions.grid(row=8,column=0,columnspan=3,sticky='w');messages=queue.Queue();proc=None;cancelled=False;pending=[]
    def append(line):log.configure(state='normal');log.insert('end',line+'\n');log.see('end');log.configure(state='disabled')
    def next_job():
        nonlocal proc
        if not pending:return
        cmd=pending.pop(0);proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=os.name!='nt');current=proc
        def read():
            for line in current.stdout:messages.put(('line',line.rstrip()))
            messages.put(('done',current.wait()))
        threading.Thread(target=read,daemon=True).start()
    def start():
        nonlocal cancelled,pending
        if proc is not None:return
        try:
            pending=commands(**{k:v.get() for k,v in values.items()},mode=mode.get(),quality=quality.get(),scale=int(scale.get()))
            if mode.get()!='reuse' and not messagebox.askyesno('Run trusted renderer?','Record the chosen performances using the explicitly pinned executable? All audio stays local.'):return
            cancelled=False;go.configure(state='disabled');stop.configure(state='normal');bar.configure(mode='indeterminate');bar.start(12);status.set('Recording and verifying native takes…');next_job()
        except Exception as e:bar.stop();go.configure(state='normal');stop.configure(state='disabled');messagebox.showerror('Cannot start',str(e))
    def cancel():
        nonlocal cancelled
        cancelled=True;pending.clear()
        if proc and proc.poll() is None:
            if os.name!='nt':os.killpg(proc.pid,signal.SIGTERM)
            else:subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True)
        status.set('Stopping local capture…')
    def poll():
        nonlocal proc
        try:
            while True:
                kind,val=messages.get_nowait()
                if kind=='line':append(val);status.set(val[:160])
                else:
                    proc=None
                    if val==0 and pending and not cancelled:
                        try:status.set('Directing verified performances…');next_job();continue
                        except Exception as ex:append(str(ex));val=1
                    pending.clear();bar.stop();bar.configure(mode='determinate',value=100 if val==0 and not cancelled else 0);go.configure(state='normal');stop.configure(state='disabled');status.set('Verified movie exported.' if val==0 and not cancelled else 'Capture stopped or failed. Previous evidence preserved.')
        except queue.Empty:pass
        root.after(100,poll)
    go=ttk.Button(actions,text='RECORD & DIRECT',style='Accent.TButton',command=start);go.pack(side='left');stop=ttk.Button(actions,text='Cancel',command=cancel,state='disabled');stop.pack(side='left',padx=12)
    def close():
        if proc is not None:cancel();return
        root.destroy()
    root.protocol('WM_DELETE_WINDOW',close);root.after(100,poll)
    if run_loop:root.mainloop()
    return root
