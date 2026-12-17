import { useEffect, useRef, useState } from 'react';
import { Activity, ArrowRight, BarChart3, Check, ChevronLeft, ChevronRight, Clock3, Download, FileJson, History, House, List, LoaderCircle, Moon, Play, Search, ShieldCheck, Sparkles, Upload, X } from 'lucide-react';
import { COLORS, STAGES, STAGE_NAMES, duration, makeReport, normalizeEpochs, parseNpy, parseResults, type Session } from './data';
import { checkServer, infer, listModels, type ModelSpec } from './inference';

type Page = 'home' | 'sessions' | 'analysis' | 'results' | 'history';
const NAV = [{ id: 'home', label: 'Trang chủ', icon: House }, { id: 'sessions', label: 'Bản ghi EEG', icon: List }, { id: 'analysis', label: 'Phân tích EEG', icon: Sparkles }, { id: 'results', label: 'Kết quả', icon: BarChart3 }, { id: 'history', label: 'Báo cáo', icon: History }] as const;
const TITLES: Record<Page, [string, string]> = {
  home: ['Tổng quan', 'Không gian phân tích giấc ngủ của bạn.'],
  sessions: ['Bản ghi EEG', 'Quản lý các bản ghi EEG của bạn.'],
  analysis: ['Phân tích EEG', 'Từ tín hiệu EEG đến năm giai đoạn giấc ngủ.'],
  results: ['Kết quả', 'Các giai đoạn được mô hình dự đoán theo thời gian.'],
  history: ['Báo cáo', 'Những kết quả bạn đã lưu trên trình duyệt này.'],
};

function download(name: string, value: string, type = 'application/json') {
  const url = URL.createObjectURL(new Blob([value], { type }));
  const link = document.createElement('a'); link.href = url; link.download = name; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function readHistory(): Session[] {
  try {
    const items = JSON.parse(localStorage.getItem('sleepcare-server-reports-v1') || '[]');
    if (!Array.isArray(items)) return [];
    return items.slice(0, 20).flatMap(p => {
      try {
        const results = parseResults(p);
        return [{ id: String(p.id), name: String(p.session), date: String(p.exported_at), note: String(p.note), epochs: results.predictions.length, results }];
      } catch { return []; }
    });
  } catch { return []; }
}

function Waveform({ samples, epoch }: { samples?: Float32Array; epoch: number }) {
  if (!samples) return <div className="empty small"><Activity /><p>Báo cáo này không có tín hiệu EEG gốc.</p></div>;
  const slice = samples.slice(epoch * 3000, (epoch + 1) * 3000);
  const normalized = normalizeEpochs(slice).values;
  const points = Array.from({ length: 600 }, (_, i) => `${i * 720 / 599},${110 - Math.max(-4, Math.min(4, normalized[i * 5])) * 20}`).join(' ');
  return <div className="wave"><svg viewBox="0 0 720 220" role="img" aria-label={`Tín hiệu EEG epoch ${epoch + 1}, cửa sổ 30 giây`}>
    <defs><pattern id="grid" width="120" height="44" patternUnits="userSpaceOnUse"><path d="M 120 0 L 0 0 0 44" fill="none" stroke="#e5ebf3" strokeWidth="1" /></pattern></defs>
    <rect width="720" height="220" fill="url(#grid)" /><rect x="240" width="120" height="220" fill="#edf3ff" />
    <polyline points={points} fill="none" stroke="#377ceb" strokeWidth="1.8" strokeLinejoin="round" />
  </svg><div className="axis">{[0, 5, 10, 15, 20, 25, 30].map(n => <span key={n}>{n}s</span>)}</div></div>;
}

function Hypnogram({ session }: { session: Session }) {
  const predictions = session.results!.predictions, order = [0, 4, 1, 2, 3];
  const y = (stage: number) => 28 + order.indexOf(stage) * 42;
  const n = predictions.length, w = 660 / n;
  return <div className="hypnogram"><svg viewBox="0 0 720 250" role="img" aria-label="Biểu đồ giai đoạn giấc ngủ theo thời gian">
    {order.map(stage => <g key={stage}><text x="0" y={y(stage) + 4}>{STAGES[stage]}</text><line x1="45" x2="708" y1={y(stage)} y2={y(stage)} stroke="#e6ebf2" /></g>)}
    {predictions.map((stage, i) => <g key={i}>{i > 0 && <line x1={45 + i * w} x2={45 + i * w} y1={y(predictions[i - 1])} y2={y(stage)} stroke="#b6c5dd" strokeWidth="1.5" />}<line x1={45 + i * w} x2={45 + (i + 1) * w} y1={y(stage)} y2={y(stage)} stroke={COLORS[stage]} strokeWidth="4" /></g>)}
    {[0, 1, 2, 3, 4].map(i => <text key={i} x={45 + i * 165} y="236" textAnchor={i === 4 ? 'end' : 'start'}>{(n / 2 * i / 4).toLocaleString('vi-VN', { maximumFractionDigits: 1 })} phút</text>)}
  </svg><div className="legend">{STAGES.map((s, i) => <span key={s}><i style={{ background: COLORS[i] }} />{s}</span>)}</div></div>;
}

export default function App() {
  const [page, setPage] = useState<Page>('home');
  const [sessions, setSessions] = useState<Session[]>([]);
  const [selectedId, setSelectedId] = useState('demo');
  const [saved, setSaved] = useState<Session[]>(readHistory);
  const [search, setSearch] = useState('');
  const [epoch, setEpoch] = useState(0);
  const [busy, setBusy] = useState(false), [progress, setProgress] = useState(0);
  const [message, setMessage] = useState(''), [error, setError] = useState('');
  const [server, setServer] = useState<'checking' | 'online' | 'offline'>('checking');
  const [models, setModels] = useState<ModelSpec[]>([]);
  const [modelKey, setModelKey] = useState('');
  const activeModel = models.find(model => model.key === modelKey);
  const analysisAbort = useRef<AbortController | null>(null);
  const upload = useRef<HTMLInputElement>(null), importFile = useRef<HTMLInputElement>(null);
  const selected = sessions.find(s => s.id === selectedId);
  const result = selected?.results;
  const counts = STAGES.map((_, i) => result?.predictions.filter(s => s === i).length || 0);
  const longest = counts.indexOf(Math.max(...counts));

  useEffect(() => {
    let active = true;
    fetch('/samples/eeg-demo.npy').then(r => { if (!r.ok) throw new Error('Không tải được EEG mô phỏng.'); return r.arrayBuffer(); })
      .then(b => { if (active) setSessions(prev => [...prev, { id: 'demo', name: 'Phiên EEG mô phỏng', date: new Date().toISOString(), note: 'Tín hiệu tổng hợp để thử giao diện; không đại diện giấc ngủ thực.', epochs: 24, samples: parseNpy(b) }]); })
      .catch(e => { if (active) setError(String(e.message)); });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    listModels(controller.signal).then(catalog => {
      if (!controller.signal.aborted) { setModels(catalog.models); setModelKey(catalog.default_model); }
    }).catch(e => {
      if (!controller.signal.aborted) { setServer('offline'); setError((e as Error).message); }
    });
    return () => { controller.abort(); analysisAbort.current?.abort(); };
  }, []);

  useEffect(() => {
    if (!activeModel) return;
    const controller = new AbortController();
    setServer('checking');
    checkServer(activeModel, controller.signal).then(() => {
      if (!controller.signal.aborted) { setServer('online'); setError(''); }
    }).catch(e => {
      if (!controller.signal.aborted) { setServer('offline'); setError((e as Error).message); }
    });
    return () => controller.abort();
  }, [activeModel]);

  async function reconnect() {
    setServer('checking'); setError('');
    try {
      const catalog = await listModels();
      setModels(catalog.models);
      setModelKey(catalog.models.some(model => model.key === modelKey) ? modelKey : catalog.default_model);
    } catch (e) { setServer('offline'); setError((e as Error).message); }
  }

  function navigate(next: Page) { setPage(next); setMessage(''); setError(''); }
  function select(session: Session) { setSelectedId(session.id); setEpoch(0); }
  async function load(file?: File, resultsOnly = false) {
    if (!file || busy) return;
    setError(''); setMessage('');
    try {
      if (file.size > 64 * 1024 * 1024) throw new Error('Giới hạn file 64 MB. Hãy chia bản ghi thành các đoạn nhỏ hơn.');
      let session: Session;
      if (resultsOnly) {
        const p = parseResults(JSON.parse(await file.text()));
        session = { id: crypto.randomUUID(), name: file.name, date: new Date().toISOString(), note: 'Báo cáo đã nhập.', epochs: p.predictions.length, results: p };
      } else {
        const values = parseNpy(await file.arrayBuffer());
        session = { id: crypto.randomUUID(), name: file.name, date: new Date().toISOString(), note: 'Bản ghi EEG do người dùng cung cấp.', epochs: values.length / 3000, samples: values };
      }
      setSessions(prev => [...prev, session]); select(session); setPage(resultsOnly ? 'results' : 'analysis');
    } catch (e) { setError((e as Error).message); }
  }

  async function analyze() {
    if (!selected?.samples || !activeModel || busy) return;
    const current = selected;
    const controller = new AbortController();
    analysisAbort.current = controller;
    setBusy(true); setProgress(0); setError(''); setMessage('');
    try {
      const values = await infer(current.samples!, activeModel, setProgress, controller.signal);
      setServer('online');
      setSessions(prev => prev.map(s => s.id === current.id ? { ...s, results: values } : s));
      if (values.flat) setMessage(`${values.flat} epoch tín hiệu hằng đã được giữ lại; cần xem xét chất lượng bản ghi.`);
      setPage('results');
    } catch (e) {
      if (controller.signal.aborted) setMessage('Đã dừng phân tích. Kết quả chưa hoàn thành không được lưu.');
      else { setServer('offline'); setError(`Không chạy được mô hình: ${(e as Error).message}`); }
    }
    finally { analysisAbort.current = null; setBusy(false); }
  }

  function saveReport() {
    if (!selected?.results) return;
    try {
      const report = makeReport(selected);
      const reportId = `${selected.id.split('::')[0]}::${selected.results.model_id || selected.results.model}`;
      const updated = [{ ...selected, id: reportId, samples: undefined }, ...saved.filter(s => s.id !== reportId)].slice(0, 20);
      localStorage.setItem('sleepcare-server-reports-v1', JSON.stringify(updated.map(s => ({ id: s.id, ...makeReport(s) }))));
      setSaved(updated); setMessage('Đã lưu báo cáo trên trình duyệt này.');
      download(`sleepcare-${selected.id.split('::')[0]}-${selected.results.model_key || 'import'}.json`, JSON.stringify(report, null, 2));
    } catch { setError('Không lưu được trên trình duyệt. Hãy dùng Xuất JSON để tải báo cáo.'); }
  }
  function exportCsv() {
    if (!result) return;
    const rows = ['epoch,start_seconds,stage,confidence', ...result.predictions.map((s, i) => `${i + 1},${i * 30},${STAGES[s]},${result.confidences[i].toFixed(6)}`)];
    download('sleepcare-predictions.csv', rows.join('\n'), 'text/csv;charset=utf-8');
  }
  function openSaved(s: Session) { setSessions(prev => prev.some(p => p.id === s.id) ? prev.map(p => p.id === s.id ? { ...p, results: s.results } : p) : [...prev, s]); select(s); navigate('results'); }

  return <div className="app">
    <aside className="sidebar">
      <a className="brand" href="#" onClick={e => { e.preventDefault(); navigate('home'); }}>
        <span className="brand-symbol"><Moon size={25} fill="currentColor" /></span>
        <span>SleepCare<span className="brand-ai">EEG ANALYSIS</span></span>
      </a>
      <nav aria-label="Điều hướng chính">{NAV.map(({ id, label, icon: Icon }) =>
        <button key={id} className={`nav-item ${page === id ? 'active' : ''}`} onClick={() => navigate(id)} aria-current={page === id ? 'page' : undefined}>
          <Icon size={20} /><span>{label}</span>
        </button>)}</nav>
      <div className="sidebar-bottom"><Activity size={17} />Nghiên cứu giấc ngủ</div>
    </aside>
    <main>
      <header className="topbar"><span>Phân tích EEG</span>
        <button className={`server-status status-${server}`} onClick={() => void reconnect()} disabled={server === 'checking' || busy} title="Kiểm tra kết nối"><i />{server === 'online' ? 'Sẵn sàng' : server === 'checking' ? 'Đang kết nối…' : 'Kết nối lại'}</button>
      </header>
      <div className="page-heading"><div><h1>{TITLES[page][0]}</h1><p>{TITLES[page][1]}</p></div>
        <button className="button secondary" onClick={() => upload.current?.click()} disabled={busy}><Upload size={17} />Tải EEG</button>
      </div>
      <input ref={upload} type="file" accept=".npy" hidden onChange={e => { void load(e.target.files?.[0]); e.target.value = ''; }} />
      <input ref={importFile} type="file" accept=".json" hidden onChange={e => { void load(e.target.files?.[0], true); e.target.value = ''; }} />
      {error && <div role="alert" className="notice error">{error}<button aria-label="Đóng lỗi" onClick={() => setError('')}><X size={16} /></button></div>}
      {message && <div role="status" className="notice"><Check size={17} />{message}</div>}

      {page === 'home' && <>
        <div className="home-grid">
          <section className="hero"><span className="eyebrow">SLEEPCARE</span><h2>Giấc ngủ,<br />qua từng tín hiệu.</h2><p>Phân tích các giai đoạn giấc ngủ từ EEG với mô hình SLARDA.</p>
            <button className="button" onClick={() => navigate('analysis')}>Bắt đầu phân tích<ArrowRight size={18} /></button>
            <div className="hero-art" aria-hidden="true"><div className="orbit" /><div className="crescent" /><svg viewBox="0 0 350 100"><path d="M0 65 Q25 65 32 45 T58 60 T85 40 T110 60 T135 30 T160 60 T195 55 T230 62 T265 45 T300 60 T350 50" fill="none" stroke="#a6c6fc" strokeWidth="2" /></svg></div>
          </section>
          <section className="card recent"><span className="eyebrow">PHIÊN ĐANG CHỌN</span><span className="round-icon"><Moon /></span><h2>{selected?.name || 'Chưa có phiên'}</h2><p>{selected ? duration(selected.epochs) : 'Tải bản ghi EEG để bắt đầu'}</p>
            <span className={`badge ${result ? 'green' : 'blue'}`}>{result ? 'Đã phân tích' : selected?.id === 'demo' ? 'Dữ liệu mô phỏng' : 'Chưa phân tích'}</span>
            <button className="text-button" onClick={() => navigate(result ? 'results' : 'analysis')}>{result ? 'Xem kết quả' : 'Mở phiên'}<ArrowRight size={16} /></button>
          </section>
        </div>
        <div className="stats"><Stat icon={<List />} value={String(sessions.length)} label="Phiên EEG" /><Stat icon={<BarChart3 />} value={String(sessions.filter(s => s.results).length)} label="Đã phân tích" tone="teal" /><Stat icon={<History />} value={String(saved.length)} label="Báo cáo đã lưu" tone="purple" /></div>
        <section className="card"><div className="card-heading"><h2>Giai đoạn giấc ngủ</h2><span className="subtle">30 giây / cửa sổ</span></div>
          <div className="stage-cards">{STAGES.map((s, i) => <span key={s}><i style={{ background: COLORS[i] }} />{s}<small>{STAGE_NAMES[i]}</small></span>)}</div>
        </section>
      </>}

      {page === 'sessions' && <>
        <div className="toolbar"><label className="search"><Search size={19} /><input aria-label="Tìm phiên EEG" placeholder="Tìm phiên EEG…" value={search} onChange={e => setSearch(e.target.value)} /></label><button className="text-button" disabled={busy} onClick={() => importFile.current?.click()}><FileJson size={17} />Nhập báo cáo</button></div>
        <div className="sessions-grid"><section className="card"><div className="card-heading"><h2>Bản ghi EEG</h2><span className="count-pill">{sessions.length}</span></div>
          <div className="session-list">{sessions.filter(s => s.name.toLowerCase().includes(search.toLowerCase())).map(s =>
            <button disabled={busy} key={s.id} onClick={() => select(s)} className={`session-row ${selectedId === s.id ? 'selected' : ''}`}>
              <span className="session-icon"><Moon size={22} /></span><span className="session-title">{s.name}<small>{s.id === 'demo' ? 'Dữ liệu mô phỏng' : s.samples ? 'Bản ghi EEG' : 'Báo cáo đã nhập'}</small></span>
              <span className="session-info">{duration(s.epochs)}<small className={`badge ${s.results ? 'green' : 'blue'}`}>{s.results ? 'Đã phân tích' : 'Chưa phân tích'}</small></span>
            </button>)}{!sessions.filter(s => s.name.toLowerCase().includes(search.toLowerCase())).length && <p className="empty">Không tìm thấy phiên.</p>}
          </div><div className="upload-hint">.npy · EEG Fpz-Cz · 100 Hz · tối đa 2.000 cửa sổ</div>
        </section><section className="card session-details"><h2>Thông tin phiên</h2>{selected ? <>
          <h3 className="selected-label">{selected.name}</h3><Info label="Kênh" value="EEG Fpz-Cz" /><Info label="Tần số" value="100 Hz" /><Info label="Thời lượng" value={duration(selected.epochs)} /><Info label="Số cửa sổ" value={String(selected.epochs)} />
          <button className="button" onClick={() => navigate(selected.results ? 'results' : 'analysis')}>{selected.results ? 'Xem kết quả' : 'Phân tích'}<ArrowRight size={17} /></button>
        </> : <p>Chưa có bản ghi.</p>}</section></div>
      </>}

      {page === 'analysis' && <>
        <div className="analysis-grid"><section className="card waveform-card"><div className="card-heading"><h2>Tín hiệu EEG</h2><span className="badge blue">Fpz-Cz · 100 Hz</span></div>
          <label className="model-picker" htmlFor="session-select">Bản ghi<select id="session-select" value={selectedId} disabled={busy || !sessions.length} onChange={e => { const next = sessions.find(s => s.id === e.target.value); if (next) select(next); }}>
            {!sessions.length && <option value="demo">Chưa có bản ghi</option>}{sessions.map(s => <option key={s.id} value={s.id}>{s.name}</option>)}
          </select></label><Waveform samples={selected?.samples} epoch={epoch} />
          {selected?.samples && <div className="epoch-control"><button aria-label="Cửa sổ trước" disabled={epoch === 0} onClick={() => setEpoch(e => e - 1)}><ChevronLeft size={18} /></button><label>Cửa sổ {epoch + 1} / {selected.epochs}<input aria-label="Chọn cửa sổ EEG" type="range" min="0" max={selected.epochs - 1} value={epoch} onChange={e => setEpoch(Number(e.target.value))} /></label><button aria-label="Cửa sổ sau" disabled={epoch >= selected.epochs - 1} onClick={() => setEpoch(e => e + 1)}><ChevronRight size={18} /></button></div>}
          <span className="subtle">Biên độ chuẩn hóa · cửa sổ 30 giây</span>
        </section><section className="card model-card"><span className="round-icon"><Sparkles /></span><h2>Mô hình phân tích</h2>
          <label className="model-picker" htmlFor="model-select">Mô hình<select id="model-select" aria-label="Mô hình" value={modelKey} disabled={busy || !models.length} onChange={e => { setModelKey(e.target.value); setError(''); setMessage(''); }} aria-describedby="model-description">
            {!models.length && <option value="">Đang tải mô hình…</option>}{models.map(model => <option key={model.key} value={model.key} disabled={!model.available}>{model.name}{!model.available ? ' · Chưa sẵn sàng' : ''}</option>)}
          </select></label><p id="model-description">{activeModel?.description || 'Đang kết nối.'}</p>
          {activeModel?.smoke_test_only && <p className="model-note">Mô hình thử nghiệm trên tập dữ liệu nhỏ.</p>}
          <Info label="Thời lượng" value={selected ? duration(selected.epochs) : '—'} /><Info label="Phân loại" value="W · N1 · N2 · N3 · REM" />
          <button className="button" disabled={busy || !selected?.samples || !activeModel?.available} onClick={() => void analyze()}>{busy ? <LoaderCircle className="spin" size={18} /> : <Play size={17} />}{busy ? `Đang phân tích ${progress}%` : 'Phân tích'}{!busy && <ArrowRight size={17} />}</button>
          {busy && <><progress value={progress} max="100" aria-label="Tiến trình phân tích" /><button className="button secondary" onClick={() => analysisAbort.current?.abort()}>Dừng phân tích</button></>}
          <p className="privacy-note"><ShieldCheck size={14} />Bản ghi được xử lý tạm thời trên máy chủ.</p>
        </section></div>
      </>}

      {page === 'results' && (!selected || !result ? <section className="card empty"><BarChart3 size={38} /><h2>Chưa có kết quả</h2><p>Phân tích một bản ghi EEG để xem kết quả.</p><button className="button" onClick={() => navigate('analysis')}>Phân tích EEG<ArrowRight size={17} /></button><button className="text-button" onClick={() => importFile.current?.click()}><FileJson size={16} />Nhập báo cáo</button></section> : <>
        <div className="result-context"><span>{selected.name}</span><span className="badge blue">{result.model}</span></div>
        {selected.id.split('::')[0] === 'demo' && <p className="subtle">Kết quả từ tín hiệu mô phỏng.</p>}
        {result.smoke_test_only && <div className="notice warning">SLARDA + DINOv3: mô hình thử nghiệm trên tập dữ liệu nhỏ.</div>}
        <div className="stats result-stats"><Stat icon={<Clock3 />} value={duration(selected.epochs)} label="Thời lượng bản ghi" /><Stat icon={<Activity />} value={String(selected.epochs)} label="Cửa sổ đã phân loại" tone="teal" /><Stat icon={<BarChart3 />} value={`${STAGES[longest]} · ${duration(counts[longest])}`} label="Giai đoạn chiếm nhiều nhất" tone="purple" /></div>
        <div className="results-grid"><section className="card"><h2>Biểu đồ giấc ngủ</h2><Hypnogram session={selected} /></section><section className="card stage-duration"><h2>Phân bố giai đoạn</h2>{STAGES.map((s, i) => <div className="stage-duration-row" key={s}><div><span><i style={{ background: COLORS[i] }} />{STAGE_NAMES[i]}</span><span>{(counts[i] / 2).toLocaleString('vi-VN')} phút</span></div><div className="bar-track"><div style={{ width: `${counts[i] / selected.epochs * 100}%`, background: COLORS[i] }} /></div></div>)}</section></div>
        <div className="report-actions"><button className="button" onClick={saveReport}><Download size={17} />Lưu báo cáo</button><button className="button secondary" onClick={exportCsv}>Xuất CSV</button><button className="button secondary" onClick={() => window.print()}>In / PDF</button><button className="text-button" onClick={() => navigate('analysis')}>Phân tích lại<ArrowRight size={16} /></button></div>
      </>)}

      {page === 'history' && <section className="card"><div className="card-heading"><div><h2>Báo cáo đã lưu</h2><p>Lưu trên trình duyệt này.</p></div><button className="text-button" disabled={busy} onClick={() => importFile.current?.click()}><FileJson size={17} />Nhập báo cáo</button></div>
        {!saved.length ? <div className="empty"><History size={36} /><h3>Chưa có báo cáo</h3></div> : saved.map(s => <div className="history-row" key={s.id}><span className="session-icon"><BarChart3 size={20} /></span><div><strong>{s.name}</strong><small>{duration(s.epochs)} · {s.results?.model}</small></div><button className="text-button" onClick={() => openSaved(s)}>Xem<ArrowRight size={16} /></button><button className="icon-button" aria-label={`Xóa báo cáo ${s.name}`} onClick={() => { try { const next = saved.filter(p => p.id !== s.id); localStorage.setItem('sleepcare-server-reports-v1', JSON.stringify(next.map(p => ({ id: p.id, ...makeReport(p) })))); setSaved(next); } catch { setError('Không cập nhật được bộ nhớ trình duyệt.'); } }}><X size={16} /></button></div>)}
      </section>}
      <footer><span><Moon size={14} />SleepCare</span><span>Công cụ nghiên cứu · Không dùng chẩn đoán</span></footer>
    </main>
  </div>;
}

function Stat({ icon, value, label, tone = 'blue' }: { icon: React.ReactNode; value: string; label: string; tone?: string }) { return <div className="card stat"><span className={`round-icon ${tone}-icon`}>{icon}</span><div><strong>{value}</strong><p>{label}</p></div></div>; }
function Info({ label, value }: { label: string; value: string }) { return <div className="info-row"><span>{label}</span><strong>{value}</strong></div>; }
