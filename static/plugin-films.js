/* Native capture-first films are a feature of Skell Motion, not a separate app. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const open = $('openPluginFilm'); const dialog = $('pluginFilmDialog');
  if (!open || !dialog) return;
  const plugin = $('pluginFilmPlugin'), song = $('pluginFilmSong'), stem = $('pluginFilmStem');
  const quality = $('pluginFilmQuality'), create = $('pluginFilmCreate'), cancel = $('pluginFilmCancel');
  const status = $('pluginFilmStatus'), progress = $('pluginFilmProgress'), result = $('pluginFilmResult');
  const list = $('pluginFilmEffects'), config = $('pluginFilmConfig');
  let catalog = [], running = null, poll = null;
  const batch = document.createElement('input'); batch.type='checkbox'; batch.checked=true; batch.id='pluginFilmCampaign';
  const batchLabel=document.createElement('label'); batchLabel.append(batch,document.createTextNode(' Also create a showcase and individual effect studies'));
  $('pluginFilmForm').append(batchLabel);
  const campaignLinks=document.createElement('div'); result.append(campaignLinks);
  function setStatus(message) { status.textContent = String(message || ''); }
  function updateReady() { create.disabled = Boolean(running) || !plugin.value || !song.files.length; }
  function selectPlugin() {
    const item = catalog.find(p => p.id === plugin.value);
    list.replaceChildren();
    for (const p of item?.performances || []) {
      const li = document.createElement('li'); li.textContent = `${p.effect} · ${p.parameter}`; list.append(li);
    }
    updateReady();
  }
  async function request(url, opts) {
    const res = await fetch(url, opts);
    const data = await res.json();
    if (!res.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Request failed');
    return data;
  }
  async function loadCatalog() {
    setStatus('Detecting registered native plugin adapters…');
    plugin.replaceChildren(new Option('Select a plugin', '')); catalog = [];
    try {
      const data = await request('/api/plugin-films/catalog'); catalog = data.plugins || [];
      for (const p of catalog) plugin.add(new Option(p.name, p.id));
      if (catalog.length === 1) plugin.value = catalog[0].id;
      config.textContent = data.separator_configured ? 'Skell Separator configured. Original stems may override the estimate.' : 'Original aligned vocal stem recommended. Without one, an estimated audio layer is used.';
      setStatus(catalog.length ? 'Choose a song and create your film.' : 'No trusted plugin adapters are registered. Configure plugin-adapters.json in the local workspace.');
    } catch (e) { setStatus(e.message); }
    selectPlugin();
  }
  function clearPoll() { if (poll !== null) clearTimeout(poll); poll = null; }
  function finish() { clearPoll(); running = null; cancel.disabled = true; updateReady(); }
  async function watch(job) {
    if (running !== job) return;
    try {
      const data = await request(`/api/jobs/${encodeURIComponent(job)}`);
      progress.value = Math.max(0, Math.min(100, Number(data.progress) || 0));
      setStatus(data.stage || data.status);
      if (data.status === 'done') {
        if (!/^\/api\/plugin-films\/[a-f0-9]{32}\/video$/.test(data.url || '')) throw Error('Verified movie URL missing');
        const video = $('pluginFilmVideo'), download = $('pluginFilmDownload');
        video.src = data.url; download.href = data.url; result.hidden = false;
        campaignLinks.replaceChildren();
        for (const item of data.report?.campaign_films || []) {
          if (!/^(?:showcase|[0-9]{2}-effect)\.mp4$/.test(item.file || '')) continue;
          const link=document.createElement('a'); link.href=data.url.replace(/\/video$/, '/campaign/'+item.file); link.textContent='Download '+String(item.effect || 'Effect study'); link.download=item.file;
          const line=document.createElement('p'); line.append(link); campaignLinks.append(line);
        }
        const failures = data.report?.failures?.length || 0;
        setStatus(failures ? `Film exported with ${failures} unavailable performance(s). Review the report before using it.` : 'Verified film exported.');
        $('pluginFilmReport').textContent = `${data.report?.layer || ''} · ${data.report?.performances?.length || 0} verified performances`;
        finish(); return;
      }
      if (data.status === 'error') { setStatus(data.error || 'Production failed. Previous captures preserved.'); finish(); return; }
      poll = setTimeout(() => watch(job), 1000);
    } catch (e) { setStatus(`Connection interrupted: ${e.message}. Select Refresh status to reconnect.`); $('pluginFilmRefresh').hidden = false; }
  }
  open.addEventListener('click', () => {
    if (!dialog.open) dialog.showModal();
    if (!running) loadCatalog(); else watch(running);
  });
  $('pluginFilmClose').addEventListener('click', () => { dialog.close(); });
  dialog.addEventListener('close', () => $('pluginFilmVideo').pause());
  plugin.addEventListener('change', selectPlugin); song.addEventListener('change', updateReady);
  $('pluginFilmForm').addEventListener('submit', async e => {
    e.preventDefault(); if (running || create.disabled) return;
    create.disabled = true; result.hidden = true; progress.value = 0;
    setStatus('Preparing local song and trusted native renderer…');
    const fd = new FormData(); fd.set('plugin', plugin.value); fd.set('song', song.files[0]); fd.set('quality', quality.value); fd.set('campaign',String(batch.checked));
    if (stem.files.length) fd.set('stem', stem.files[0]);
    try {
      const data = await request('/api/plugin-films/create', {method:'POST',body:fd});
      if (!/^[a-f0-9]{32}$/.test(data.job_id || '')) throw Error('Invalid job identifier');
      running = data.job_id; cancel.disabled = false; watch(running);
    } catch (e) { setStatus(e.message); updateReady(); }
  });
  cancel.addEventListener('click', async () => {
    if (!running) return;
    try { await request(`/api/jobs/${encodeURIComponent(running)}/cancel`, {method:'POST'}); setStatus('Cancelling at a safe stage boundary…'); cancel.disabled = true; }
    catch (e) { setStatus(e.message); }
  });
  $('pluginFilmRefresh').addEventListener('click', () => { $('pluginFilmRefresh').hidden = true; if (running) watch(running); else loadCatalog(); });
})();
