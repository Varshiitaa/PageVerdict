import React, { useState, useEffect, useRef } from 'react';
import { 
  FileText, Upload, Sparkles,   
   ShieldCheck, MapPin, Eye,  RefreshCw,
  Layers, ArrowUpRight,   Files, Plus
} from 'lucide-react';

interface DocInstance {
  id: string;
  type: string;
  label: string;
  start_page: number;
  end_page: number;
  page_count: number;
  metadata: Record<string, any>;
}

interface Summary {
  package_id: string;
  total_pages: number;
  health_score: number;
  health_breakdown: Record<string, number>;
  doc_instances: DocInstance[];
  truth_matrix: Record<string, Record<string, any>>;
  evidence_count?: number;
  evidence_types?: Record<string, number>;
  detected_pkg_id?: string;
  suggested_questions?: Array<{ label: string; q: string; expected_answer?: string; kind?: string }>;
}

interface Evidence {
  evidence_id?: string;
  page_index: number;
  bbox: [number, number, number, number];
  doc_type: string;
  content_preview?: string;
}

interface ChatMessage {
  sender: 'user' | 'assistant';
  text: string;
  trace?: Array<{ agent: string; action: string }>;
  evidence?: Evidence[];
}

interface LazyPdfPageProps {
  pageIndex: number;
  activeHighlight: Evidence[] | null;
  onRef: (el: HTMLDivElement | null) => void;
  isTargeted?: boolean;
}

function LazyPdfPage({ pageIndex, activeHighlight, onRef, isTargeted }: LazyPdfPageProps) {
  const [imageLoaded, setImageLoaded] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  const setRefs = (el: HTMLDivElement | null) => {
    containerRef.current = el;
    onRef(el);
  };

  const pageHighlights = activeHighlight ? activeHighlight.filter(hl => hl.page_index === pageIndex) : [];

  return (
    <div 
      ref={setRefs}
      id={`page-wrapper-${pageIndex}`}
      className={`pdf-render-wrapper ${isTargeted ? 'targeted-page-ring' : ''}`}
      style={{ 
        position: 'relative', 
        minHeight: '820px', 
        width: '100%', 
        maxWidth: '720px', 
        background: '#0d1322', 
        display: 'flex', 
        flexDirection: 'column',
        alignItems: 'center', 
        justifyContent: 'center',
        margin: '0 auto',
        borderRadius: '12px',
        border: isTargeted ? '2px solid #38bdf8' : '1px solid rgba(255, 255, 255, 0.1)',
        boxShadow: isTargeted ? '0 0 35px rgba(56, 189, 248, 0.5)' : '0 20px 45px rgba(0, 0, 0, 0.6)',
        transition: 'all 0.3s ease'
      }}
    >
      <div className="pdf-page-label">
        <span className="page-badge">PAGE {pageIndex + 1}</span>
        {pageHighlights.length > 0 && (
          <span className="evidence-badge-tag">
            🎯 {pageHighlights.length} Verified Evidence Target{pageHighlights.length > 1 ? 's' : ''}
          </span>
        )}
      </div>
      
      <div style={{ position: 'relative', width: '100%', display: 'flex', justifyContent: 'center' }}>
        <img 
          src={`/api/page/${pageIndex}/render`} 
          alt={`Page ${pageIndex + 1}`}
          className="pdf-image"
          loading="lazy"
          onLoad={() => setImageLoaded(true)}
          style={{ 
            width: '100%', 
            height: 'auto', 
            display: 'block', 
            background: 'white',
            borderRadius: '8px'
          }}
        />

        {!imageLoaded && (
          <div className="page-skeleton-loader">
            <div className="pulse-spinner" />
            <span>Rendering Page {pageIndex + 1}...</span>
          </div>
        )}

        {/* Highlight coordinates overlay */}
        {pageHighlights.map((hl, hIdx) => {
          const [x0, y0, x1, y1] = hl.bbox;
          const left = `${Math.max(0, Math.min(95, (x0 / 612) * 100))}%`;
          const top = `${Math.max(0, Math.min(95, (y0 / 792) * 100))}%`;
          const width = `${Math.max(4, Math.min(100, ((x1 - x0) / 612) * 100))}%`;
          const height = `${Math.max(2.5, Math.min(100, ((y1 - y0) / 792) * 100))}%`;
          
          return (
            <div 
              key={hIdx}
              className="pdf-highlight-glow"
              style={{ left, top, width, height }}
            >
              <div className="highlight-tag-pill">
                Verified Source
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default function App() {
  const [files, setFiles] = useState<File[]>([]);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [activeHighlight, setActiveHighlight] = useState<Evidence[] | null>(null);
  const [activeDocInstance, setActiveDocInstance] = useState<string | null>(null);
  const [targetPageIndex, setTargetPageIndex] = useState<number | null>(null);
  
  // QA Chat state
  const [question, setQuestion] = useState('');
  const [chatLog, setChatLog] = useState<ChatMessage[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadStage, setUploadStage] = useState('Extracting OCR Text & Tables...');
  const [availablePackages, setAvailablePackages] = useState<Array<{ package_id: string; label: string; size_mb: number }>>([
    { package_id: 'sample_bank_doc', label: 'sample_bank_doc (3.5 MB - Fast Demo)', size_mb: 3.5 },
    { package_id: 'pkg_000016', label: 'pkg_000016 (18.5 MB - Full Loan Package)', size_mb: 18.5 },
  ]);
  const [selectedPkgId, setSelectedPkgId] = useState<string>('sample_bank_doc');

  useEffect(() => {
    fetch('/api/packages')
      .then(res => res.json())
      .then(data => {
        if (data.packages && data.packages.length > 0) {
          setAvailablePackages(data.packages);
          setSelectedPkgId(data.packages[0].package_id);
        }
      })
      .catch(err => console.error('Error fetching packages:', err));
  }, []);

  // Presentation Pre-built Questions
  const prebuiltQuestions = [
    { label: "👤 Borrower Name", q: "What is the borrower's full name?" },
    { label: "🔒 Social Security #", q: "What is the borrower's masked Social Security number?" },
    { label: "🏦 Lender Entity", q: "Who is the lender on this loan?" },
    { label: "🎯 Loan Purpose", q: "What is the loan purpose (e.g. purchase or refinance)?" },
    { label: "💰 Loan Amount", q: "What is the loan amount?" },
    { label: "📈 Interest Rate", q: "What is the note interest rate?" },
    { label: "📍 Property Address", q: "What is the subject property address?" },
    { label: "💵 Ending Balance", q: "What is the ending balance on the checking statement?" },
    { label: "📄 Total Pages", q: "How many total pages are in this loan file?" }
  ];
  
  const pageRefs = useRef<Record<number, HTMLDivElement | null>>({});
  const viewerContainerRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Smooth simulated progress bar for large multi-page scans
  useEffect(() => {
    let timer: any;
    if (isUploading) {
      setUploadProgress(10);
      setUploadStage('Reading PDF document structure...');
      
      timer = setInterval(() => {
        setUploadProgress(prev => {
          if (prev < 40) {
            setUploadStage('Merging & parsing OCR text streams...');
            return prev + 6;
          }
          if (prev < 75) {
            setUploadStage('Building multi-hop evidence store...');
            return prev + 4;
          }
          if (prev < 92) {
            setUploadStage('Generating document truth matrix & indices...');
            return prev + 2;
          }
          return prev;
        });
      }, 350);
    } else {
      if (uploadProgress > 0) {
        setUploadProgress(100);
        setUploadStage('Analysis Complete 100%');
      }
    }
    return () => clearInterval(timer);
  }, [isUploading]);

  const handleQuickLoadPackage = async (pkgIdToLoad?: string) => {
    const pkgId = pkgIdToLoad || selectedPkgId;
    if (!pkgId) return;

    setIsUploading(true);
    setUploadProgress(15);
    setUploadStage(`Direct Loading ${pkgId} from local bank dataset...`);
    setSummary(null);
    setChatLog([]);
    setActiveHighlight(null);
    setTargetPageIndex(null);

    // Mock a simulated file object for viewer
    setFiles([new File([], `${pkgId}.pdf`, { type: 'application/pdf' })]);

    try {
      setUploadProgress(45);
      const res = await fetch('/api/load-package', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ package_id: pkgId })
      });
      if (!res.ok) throw new Error('Failed to load pre-indexed package');
      setUploadProgress(85);
      const data = await res.json();
      setSummary(data);
      if (data.doc_instances && data.doc_instances.length > 0) {
        setActiveDocInstance(data.doc_instances[0].id);
      }
      setUploadProgress(100);
    } catch (err) {
      console.error(err);
      alert('Failed to direct-load package from dataset. Ensure backend is running.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFiles = e.target.files ? Array.from(e.target.files) : [];
    if (selectedFiles.length === 0) return;

    setFiles(selectedFiles);
    setIsUploading(true);
    setSummary(null);
    setChatLog([]);
    setActiveHighlight(null);
    setTargetPageIndex(null);

    const formData = new FormData();
    selectedFiles.forEach(f => {
      formData.append('files', f);
    });

    try {
      const res = await fetch('/api/upload', {
        method: 'POST',
        body: formData
      });
      if (!res.ok) throw new Error('Upload failed');
      const data = await res.json();
      setSummary(data);
      if (data.doc_instances && data.doc_instances.length > 0) {
        setActiveDocInstance(data.doc_instances[0].id);
      }
      setUploadProgress(100);
    } catch (err) {
      console.error(err);
      alert('Failed to upload/analyze the PDF files. Make sure backend is running on port 8000.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleQuerySubmit = async (e?: React.FormEvent, customQ?: string) => {
    if (e) e.preventDefault();
    const queryText = customQ || question;
    if (!queryText.trim() || files.length === 0) return;

    const userMsg: ChatMessage = { sender: 'user', text: queryText };
    setChatLog(prev => [...prev, userMsg]);
    setIsLoading(true);
    if (!customQ) setQuestion('');

    try {
      const res = await fetch('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: queryText })
      });
      const data = await res.json();
      
      const assistantMsg: ChatMessage = {
        sender: 'assistant',
        text: data.answer || "No response generated.",
        trace: data.trace,
        evidence: data.evidence
      };
      
      setChatLog(prev => [...prev, assistantMsg]);
      
      // Auto-scroll to first evidence source tag
      if (data.evidence && data.evidence.length > 0) {
        scrollToEvidence(data.evidence[0]);
      }
    } catch (err) {
      console.error('Query error:', err);
    } finally {
      setIsLoading(false);
    }
  };

  const scrollToEvidence = (ev: Evidence) => {
    setTargetPageIndex(ev.page_index);
    setActiveHighlight([ev]);
    const pageEl = pageRefs.current[ev.page_index];
    if (pageEl) {
      pageEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  const scrollToPage = (pageIdx: number) => {
    setTargetPageIndex(pageIdx);
    const pageEl = pageRefs.current[pageIdx];
    if (pageEl) {
      pageEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  const handleDocInstanceClick = (doc: DocInstance) => {
    setActiveDocInstance(doc.id);
    scrollToPage(doc.start_page);
  };

  return (
    <div className="app-container">
      {/* Top Header */}
      <header className="app-header glass-panel">
        <div className="brand">
          <div className="brand-icon">
            <ShieldCheck size={26} className="text-cyan-400" />
          </div>
          <div>
            <div className="brand-row">
              <h1>PageVerdict</h1>
              <span className="badge-pill">Presentation Ready</span>
              <span className="api-badge-pill">🛡️ Fail-Safe AI Engine Active</span>
            </div>
            <div className="brand-subtitle">Bank Statements, Payslips & Multi-File Package Verifier</div>
          </div>
        </div>

        <div className="header-actions">
          {files.length > 0 && (
            <div className="active-file-pill">
              <Files size={16} className="text-emerald-400" />
              <span>
                {files.length === 1 ? files[0].name : `${files.length} Files Merged`}
              </span>
              <span className="file-badge">({summary?.total_pages || 1} pages total)</span>
            </div>
          )}
          {files.length > 0 && (
            <button 
              className="btn-upload-new" 
              onClick={() => {
                setFiles([]);
                setSummary(null);
                setUploadProgress(0);
              }}
            >
              <RefreshCw size={14} />
              New Scan
            </button>
          )}
        </div>
      </header>

      {/* Uploading Progress Screen */}
      {isUploading && (
        <div className="upload-progress-overlay glass-panel">
          <div className="progress-card">
            <div className="progress-spinner-ring" />
            <h3>Processing Document Package</h3>
            <p className="progress-subtitle">{uploadStage}</p>
            
            <div className="progress-bar-container">
              <div 
                className="progress-bar-fill" 
                style={{ width: `${uploadProgress}%` }}
              />
            </div>
            <div className="progress-percentage-label">
              <span>Status</span>
              <span>{uploadProgress}%</span>
            </div>

            <div className="progress-features-list">
              <div className="feature-item active">✓ Multi-file PDF Concatenation & OCR Indexing</div>
              <div className="feature-item active">✓ Mathematical Balance Reconciliation</div>
              <div className="feature-item active">✓ Deterministic Fallback & Coordinate Cache</div>
            </div>
          </div>
        </div>
      )}

      {/* Main Workspace */}
      {files.length === 0 && !isUploading ? (
        <div className="upload-hero">
          <div className="glass-panel upload-card">
            <div className="upload-icon-wrapper">
              <Upload size={38} className="text-cyan-400" />
            </div>
            <h2 className="upload-title">Upload Bank Documents & Statements</h2>
            <p className="upload-desc">
              Select one or <strong>multiple PDF files</strong> (bank statements, payslips, W-2 forms). PageVerdict automatically combines multi-document packages and extracts verifiable answers with page-level citations.
            </p>
            
            <input 
              type="file" 
              accept=".pdf" 
              multiple 
              ref={fileInputRef}
              onChange={handleFileUpload} 
              id="pdf-upload-input" 
              style={{ display: 'none' }}
            />
            
            {availablePackages.length > 0 && (
              <div style={{
                marginBottom: '20px',
                padding: '16px 20px',
                background: 'rgba(56, 189, 248, 0.08)',
                border: '1px solid rgba(56, 189, 248, 0.3)',
                borderRadius: '12px',
                display: 'flex',
                flexDirection: 'column',
                gap: '12px',
                textAlign: 'left'
              }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <span style={{ fontSize: '0.85rem', fontWeight: 600, color: '#38bdf8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                    ⚡ Instant 1-Click Load (Bank Dataset)
                  </span>
                  <span style={{ fontSize: '0.75rem', color: '#94a3b8' }}>
                    {availablePackages.length} packages ready
                  </span>
                </div>
                <div style={{ display: 'flex', gap: '10px', alignItems: 'center' }}>
                  <select 
                    value={selectedPkgId} 
                    onChange={e => setSelectedPkgId(e.target.value)}
                    style={{
                      flex: 1,
                      padding: '10px 14px',
                      background: 'rgba(15, 23, 42, 0.8)',
                      color: '#f8fafc',
                      border: '1px solid rgba(255, 255, 255, 0.15)',
                      borderRadius: '8px',
                      fontSize: '0.9rem',
                      outline: 'none',
                      cursor: 'pointer'
                    }}
                  >
                    {availablePackages.map(p => (
                      <option key={p.package_id} value={p.package_id}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                  <button 
                    onClick={() => handleQuickLoadPackage()}
                    style={{
                      padding: '10px 20px',
                      background: 'linear-gradient(135deg, #0ea5e9 0%, #0284c7 100%)',
                      color: '#ffffff',
                      border: 'none',
                      borderRadius: '8px',
                      fontWeight: 600,
                      fontSize: '0.9rem',
                      cursor: 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '6px',
                      whiteSpace: 'nowrap'
                    }}
                  >
                    <span>⚡ Load Instantly</span>
                  </button>
                </div>
              </div>
            )}

            <div style={{ display: 'flex', gap: '12px', alignItems: 'center', justifyContent: 'center' }}>
              <button 
                onClick={() => fileInputRef.current?.click()}
                className="upload-action-btn"
              >
                <Plus size={18} />
                Or Browse PDF Document(s)...
              </button>
            </div>

            <div className="upload-tip-box">
              <span>💡 Presentation Tip:</span> Select multiple PDFs at once (hold Ctrl/Cmd) or drag a complete loan package to see multi-file citation matching in real time.
            </div>
          </div>
        </div>
      ) : summary && !isUploading ? (
        <div className="workspace-layout">
          {/* Left Panel: Document Sections & Pagination */}
          <div className="sidebar-panel">
            <div className="document-tree glass-panel">
              <div className="tree-header">
                <Layers size={16} />
                <span>Document Sections</span>
              </div>
              <ul className="tree-list">
                {summary.doc_instances.map(doc => (
                  <li 
                    key={doc.id}
                    className={`tree-item ${activeDocInstance === doc.id ? 'active' : ''}`}
                    onClick={() => handleDocInstanceClick(doc)}
                  >
                    <div className="tree-item-title">
                      <FileText size={14} />
                      <span>{doc.label}</span>
                    </div>
                    <span className="tree-badge">p.{doc.start_page + 1}-{doc.end_page + 1}</span>
                  </li>
                ))}
              </ul>
            </div>

            {/* Extracted File Parameters */}
            <div className="glass-panel metadata-panel">
              <div className="tree-header">
                <ShieldCheck size={16} />
                <span>Extracted File Parameters</span>
              </div>
              <div className="meta-scroll">
                {summary.doc_instances.map(doc => (
                  Object.keys(doc.metadata).length > 0 && (
                    <div key={doc.id} className="meta-group">
                      <div className="meta-group-title">{doc.label}</div>
                      {Object.entries(doc.metadata).map(([k, v]) => (
                        <div key={k} className="meta-row">
                          <span className="meta-label">{k.replace(/_/g, ' ')}:</span>
                          <span className="meta-value">{String(v)}</span>
                        </div>
                      ))}
                    </div>
                  )
                ))}
              </div>
            </div>
          </div>

          {/* Center Panel: Full PDF Viewer with Evidence Highlighting */}
          <div className="center-panel">
            <div className="pdf-container glass-panel">
              <div className="pdf-toolbar">
                <div className="toolbar-left">
                  <Eye size={16} className="text-cyan-400" />
                  <span className="toolbar-title">Full Document Viewer</span>
                </div>
                <div className="toolbar-right">
                  <span className="page-count-tag">{summary.total_pages} Pages Indexed</span>
                  {targetPageIndex !== null && (
                    <span className="active-focus-tag">
                      <MapPin size={12} /> Focused on Page {targetPageIndex + 1}
                    </span>
                  )}
                </div>
              </div>

              <div className="pdf-viewport" ref={viewerContainerRef}>
                {Array.from({ length: summary.total_pages }).map((_, idx) => (
                  <LazyPdfPage 
                    key={idx}
                    pageIndex={idx}
                    activeHighlight={activeHighlight}
                    isTargeted={targetPageIndex === idx}
                    onRef={el => pageRefs.current[idx] = el}
                  />
                ))}
              </div>
            </div>
          </div>

          {/* Right Panel: QA Assistant with Presentation Questions */}
          <div className="qa-panel glass-panel">
            <div className="qa-header">
              <div className="flex-between">
                <div className="qa-title-wrap">
                  <Sparkles size={18} className="text-cyan-400" />
                  <h3>Forensic Agent Engine</h3>
                </div>
                <span className="evidence-counter">
                  {summary.evidence_count ?? 0} Evidence Nodes
                </span>
              </div>
              <p className="qa-subtitle">
                Ask any question or click a pre-built presentation query below. Click citations to view the exact verified page and highlight.
              </p>
            </div>

            {/* Prebuilt Presentation Questions */}
            <div className="sample-questions-wrap">
              <span className="sample-label">⚡ Pre-built Presentation Queries:</span>
              <div className="sample-chips">
                {(summary?.suggested_questions && summary.suggested_questions.length > 0
                  ? summary.suggested_questions
                  : prebuiltQuestions
                ).map((item, i) => (
                  <button 
                    key={i} 
                    className="chip-btn"
                    onClick={() => handleQuerySubmit(undefined, item.q)}
                    title={item.q}
                  >
                    {item.q.length > 48 ? `${item.q.slice(0, 48)}...` : item.q}
                  </button>
                ))}
              </div>
            </div>

            <div className="qa-conversation">
              {chatLog.length === 0 && (
                <div className="chat-empty-state">
                  <div className="empty-icon">💬</div>
                  <h4>Ready for Queries</h4>
                  <p>Click any pre-built question button above or type your own question below.</p>
                </div>
              )}

              {chatLog.map((msg, i) => (
                <div key={i} className={`chat-bubble ${msg.sender}`}>
                  <div className="message-content">{msg.text}</div>

                  {/* Supporting Evidence Source Tags */}
                  {msg.evidence && msg.evidence.length > 0 && (
                    <div className="evidence-trail">
                      <div className="evidence-trail-title">
                        <MapPin size={13} className="text-cyan-400" />
                        <span>Source Location (Click to jump & highlight)</span>
                      </div>
                      
                      <div className="citations-list">
                        {msg.evidence.map((ev, idx) => (
                          <div 
                            key={idx} 
                            className="citation-card"
                            onClick={() => scrollToEvidence(ev)}
                            title="Click to jump directly to this page and highlight source data"
                          >
                            <div className="citation-header-row">
                              <span className="source-tag-pill">
                                📍 PAGE {ev.page_index + 1}
                              </span>
                              <span className="doc-type-pill">
                                {String(ev.doc_type || 'SOURCE').toUpperCase()}
                              </span>
                              <ArrowUpRight size={13} className="text-cyan-400" />
                            </div>

                            {ev.content_preview && (
                              <div className="citation-snippet">
                                "{ev.content_preview}"
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Reasoning Trace */}
                  {msg.trace && msg.trace.length > 0 && (
                    <div className="agent-activity-box">
                      <div className="activity-header">⚡ Agent Verification Trace</div>
                      {msg.trace.map((step, idx) => (
                        <div key={idx} className="activity-step">
                          <span className="activity-name">[{step.agent}]</span>
                          <span className="activity-detail">{step.action}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}

              {isLoading && (
                <div className="chat-bubble assistant">
                  <div className="typing-loader">
                    <span className="typing-dot"></span>
                    <span className="typing-dot"></span>
                    <span className="typing-dot"></span>
                  </div>
                  <span className="analyzing-text">Locating evidence coordinates & cross-checking data...</span>
                </div>
              )}
            </div>

            {/* Chat Input */}
            <form className="qa-input-bar" onSubmit={handleQuerySubmit}>
              <input 
                type="text" 
                placeholder="Ask about this document (e.g. gross salary, employer, dates)..." 
                className="qa-input"
                value={question}
                onChange={e => setQuestion(e.target.value)}
              />
              <button 
                type="submit" 
                disabled={!question.trim() || isLoading}
                className="qa-send-btn"
              >
                Send
              </button>
            </form>
          </div>
        </div>
      ) : null}
    </div>
  );
}
