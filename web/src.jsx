import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

const groups = { text: 'Text', audio: 'Audio', image: 'Images' };
const imageTypes = 'image/png,image/jpeg,image/webp';

function FileField({ label, accept, file, onChange, hint }) {
  const input = useRef(null);
  const [dragging, setDragging] = useState(false);

  return (
    <div className="field">
      <label>{label}</label>
      <button
        type="button"
        className={dragging ? 'drop dragging' : 'drop'}
        onClick={() => input.current.click()}
        onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          onChange(event.dataTransfer.files[0] ?? null);
        }}
      >
        <span className="upload-icon" aria-hidden="true">↑</span>
        <strong>{file?.name ?? 'Drop a file here or browse'}</strong>
        <small>{hint}</small>
      </button>
      <input ref={input} hidden type="file" accept={accept} aria-label={label}
        onChange={(event) => {
          onChange(event.target.files[0] ?? null);
          event.target.value = '';
        }} />
    </div>
  );
}

function Workspace({ method }) {
  const [mode, setMode] = useState(method.action);
  const [input, setInput] = useState('');
  const [file, setFile] = useState(null);
  const [logo, setLogo] = useState(null);
  const [payload, setPayload] = useState('');
  const [key, setKey] = useState('');
  const [result, setResult] = useState(null);
  const [preview, setPreview] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const resultFile = result?.file;

  useEffect(() => {
    if (!resultFile) {
      setPreview(null);
      return;
    }
    const url = URL.createObjectURL(resultFile);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [resultFile]);

  const usesText = method.media === 'text' || mode === 'generate';
  const createLabel = method.action === 'generate' ? 'Generate' : 'Embed watermark';
  const detection = result?.detection;
  const isDetection = typeof detection?.detected === 'boolean';
  const metrics = Object.entries(detection?.metrics ?? {});

  function changeMode(next) {
    setMode(next);
    setResult(null);
    setError('');
  }

  async function request(action, sourceText, sourceFile) {
    const body = new FormData();
    if (method.media === 'text' || action === 'generate') body.set('text', sourceText);
    else if (sourceFile) body.set('file', sourceFile);
    if (action === 'embed' && logo) body.set('logo', logo);
    if (payload) body.set('payload', payload);
    if (key) body.set('key', key);

    const response = await fetch(`/api/methods/${method.id}/${action}`, { method: 'POST', body });
    if (!response.ok) {
      const data = await response.json().catch(() => null);
      throw new Error(typeof data?.detail === 'string' ? data.detail : `Request failed (${response.status}).`);
    }
    if (response.headers.get('content-type')?.includes('application/json')) {
      return response.json();
    }

    const blob = await response.blob();
    const extension = method.media === 'audio' ? 'wav' : 'png';
    return { file: new File([blob], `${method.id}.${extension}`, { type: blob.type }) };
  }

  async function run(action, sourceText, sourceFile) {
    if (busy) return;

    setBusy(true);
    setError('');
    setResult(null);
    try {
      const output = await request(action, sourceText, sourceFile);
      setResult(action === 'detect' ? { detection: output } : output);
    } catch (failure) {
      setError(failure.message);
    } finally {
      setBusy(false);
    }
  }

  function verifyResult() {
    if (result.file) setFile(result.file);
    else setInput(result.text);
    setMode('detect');
    run('detect', result.text, result.file);
  }

  return (
    <>
      <header className="intro">
        <p className="category">{groups[method.media]}</p>
        <h1>{method.name}</h1>
        <p>{method.description}</p>
      </header>

      <div className="panel">
        <div className="modes" aria-label="Action">
          <button type="button" disabled={busy} aria-pressed={mode === method.action}
            onClick={() => changeMode(method.action)}>{createLabel}</button>
          <button type="button" disabled={busy} aria-pressed={mode === 'detect'}
            onClick={() => changeMode('detect')}>Check</button>
        </div>

        <form onSubmit={(event) => {
          event.preventDefault();
          run(mode, input, file);
        }}>
          <fieldset disabled={busy}>
            {usesText ? (
              <label className="field">
                {mode === 'detect' ? 'Text to check' : 'Prompt'}
                <textarea required maxLength={4000} value={input} onChange={(event) => setInput(event.target.value)}
                  placeholder={mode === 'detect' ? 'Paste text' : 'Enter a text prompt'} />
              </label>
            ) : (
              <FileField label={method.media === 'audio' ? 'Audio file' : 'Image'}
                hint={method.media === 'audio' ? 'WAV · 0.1–30 s · up to 24 MiB' : 'PNG, JPEG, WebP · up to 4 MP and 24 MiB'}
                accept={method.media === 'audio' ? '.wav,audio/wav' : imageTypes}
                file={file} onChange={setFile} />
            )}
            {method.payload === 'logo' && mode === 'embed' && (
              <FileField label="Logo" hint="PNG, JPEG, WebP" accept={imageTypes} file={logo} onChange={setLogo} />
            )}
            {method.payload === 'stamp' && (
              <label className="field">
                {mode === 'detect' ? 'Expected message' : 'Message'}
                <input value={payload} maxLength={7} placeholder="Stega!!"
                  onChange={(event) => setPayload(event.target.value)} />
                <small>Up to 7 UTF-8 bytes</small>
              </label>
            )}
            {method.payload === 'audio_id' && (
              <label className="field">
                {mode === 'detect' ? 'Expected ID' : 'Watermark ID'}
                <input type="number" min="0" max="65535" step="1" value={payload} placeholder="16723"
                  onChange={(event) => setPayload(event.target.value)} />
              </label>
            )}
            {method.keyed && (
              <label className="field">
                Key
                <input required type="password" maxLength={128} value={key} onChange={(event) => setKey(event.target.value)}
                  placeholder="Use the same key to embed and check" />
              </label>
            )}
            <button type="submit" className="primary"
              disabled={(!usesText && !file) || (method.payload === 'logo' && mode === 'embed' && !logo)}>
              {mode === 'detect' ? 'Check for watermark' : createLabel}
            </button>
          </fieldset>
        </form>
        {busy && <p role="status">Processing… Model weights may download on first use.</p>}
        {error && <p className="error" role="alert">{error}</p>}
      </div>

      {result && (
        <section className="panel result" aria-live="polite">
          <div className="result-heading">
            <h2>{mode === 'detect' ? 'Watermark check' : 'Result'}</h2>
            {isDetection && (
              <span className="detection-status" data-detected={detection.detected}>
                {detection.detected ? 'Detected' : 'Not detected'}
              </span>
            )}
          </div>
          {preview && method.media === 'image' && <img src={preview} alt="Watermarked image" />}
          {preview && method.media === 'audio' && <audio src={preview} controls />}
          {result.text !== undefined && <pre className="generated">{result.text || 'The model returned no text.'}</pre>}
          {detection?.payload?.image && <img src={detection.payload.image} alt="Extracted watermark" />}
          {typeof detection?.payload === 'string' && <p>Message · {detection.payload}</p>}
          {detection?.payload?.bits && <p>ID · {detection.payload.id} <code>{detection.payload.bits}</code></p>}
          {isDetection && (
            <div className="detection-metrics">
              <h3>Detection metrics</h3>
              {metrics.length > 0 ? (
                <dl>{metrics.map(([name, value]) => (
                  <div key={name}><dt>{name}</dt><dd>{value == null ? '—' : String(value)}</dd></div>
                ))}</dl>
              ) : (
                <p>No metrics available for this check.</p>
              )}
            </div>
          )}
          {(result.file || result.text) && (
            <div className="actions">
              {preview && <a className="secondary" href={preview} download={result.file.name}>Download</a>}
              {result.text && <a className="secondary" href={`data:text/plain;charset=utf-8,${encodeURIComponent(result.text)}`}
                download={`${method.id}.txt`}>Download</a>}
              <button type="button" className="secondary" onClick={verifyResult}>Check result</button>
            </div>
          )}
        </section>
      )}
    </>
  );
}

function App() {
  const [methods, setMethods] = useState([]);
  const [selected, setSelected] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    fetch('/api/methods')
      .then((response) => {
        if (!response.ok) throw new Error();
        return response.json();
      })
      .then((data) => {
        setMethods(data);
        setSelected(data[0]?.id ?? '');
      })
      .catch(() => setError('Could not load watermark methods. Refresh the page to try again.'));
  }, []);

  const method = methods.find(({ id }) => id === selected);

  return (
    <div className="layout">
      <aside>
        <div className="brand"><span aria-hidden="true">◈</span> Watermarks</div>
        <nav aria-label="Methods">
          {Object.entries(groups).map(([media, label]) => (
            <div className="nav-group" key={media}>
              <p>{label}</p>
              {methods.filter((item) => item.media === media).map((item) => (
                <button key={item.id} aria-current={item.id === selected ? 'true' : undefined}
                  onClick={() => setSelected(item.id)}>{item.name}</button>
              ))}
            </div>
          ))}
        </nav>
      </aside>
      <main>
        {error && <p role="alert" className="error">{error}</p>}
        {!error && !method && <p role="status">Loading methods…</p>}
        {method && <Workspace key={method.id} method={method} />}
      </main>
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
