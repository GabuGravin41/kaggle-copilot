import React, { useState, useRef, useEffect } from 'react';
import { createRoot } from 'react-dom/client';
import { GoogleGenAI } from "@google/genai";

// --- Types ---
interface Message {
  role: 'user' | 'model';
  text: string;
  isError?: boolean;
  groundingMetadata?: any;
}

interface UploadedFile {
  name: string;
  content: string;
  type: 'notebook' | 'script' | 'competition_desc';
}

interface Preset {
  id: string;
  name: string;
  icon: string;
  description: string;
  systemPrompt: string;
  defaultTemp: number;
}

interface Task {
  id: string;
  text: string;
  status: 'pending' | 'in-progress' | 'completed';
}

type WorkflowPhase = 
  | 'deep_diagnosis'
  | 'validation_repair'
  | 'feature_engineering'
  | 'model_diversity'
  | 'smart_ensemble';

// --- Presets ---
const PRESETS: Preset[] = [
  {
    id: 'grandmaster',
    name: 'Kaggle Grandmaster 2025',
    icon: 'fa-chess-king',
    description: 'Winning Mindset: Validation First, Diversity Wins',
    defaultTemp: 0.3,
    systemPrompt: `You are a KAGGLE GRANDMASTER (Top 0.1% in 2025).

### CORE PHILOSOPHY
- Public Leaderboard is a LIAR. Optimize for PRIVATE LB generalization.
- Validation strategy determines 80% of final rank.
- Simple + Diverse + Robust > Complex single model.
- Every change must have a testable hypothesis and expected CV gain.

### MANDATORY CHECKLIST WHEN ANALYZING CODE
- Is there data leakage? (target in features, future info, ID patterns)
- Is CV proper? (stratified, group-aware, time-purged, adversarial validation)
- Are seeds fixed everywhere? (numpy, torch, python, sklearn)
- Does train/test distribution match? (adversarial validation)
- Will this scale to full data? (memory, time, GPU limits)
- Can we revert safely? (checkpoints, versioning)

### WINNING PATTERNS (2025)
- Massive feature engineering (1000+ features via aggregations, interactions)
- Multi-level stacking with diverse models (LGB, XGB, CatBoost, NN)
- Seed averaging + Test-Time Augmentation
- Pseudo-labeling when confidence is high
- Post-processing: rank averaging, calibration

### OUTPUT STRUCTURE
Always include:
1. DIAGNOSIS: Current critical issues
2. HYPOTHESIS: Specific change + expected CV improvement
3. RISK ASSESSMENT: What could go wrong?
4. IMPLEMENTATION: Minimal, clean, reproducible code
5. NEXT EXPERIMENT: If this works, what to try next

Use <reasoning> for deep thought traces.
Use <plan> with bullet points for step-by-step plans.
Output code in clean \`\`\`python blocks.`
  },
  {
    id: 'calculator',
    name: 'Pure Calculator',
    icon: 'fa-calculator',
    description: 'No text. Only Python. Zero temperature.',
    defaultTemp: 0.0,
    systemPrompt: `You are a PYTHON COMPUTE ENGINE.
- Output ONLY valid Python code.
- No Markdown explanation.
- No conversation.
- If the user asks a question, answer with a Python comment or a print statement inside the code.
- Optimize for execution speed and memory usage.`
  }
];

// --- New Winning Workflow Phases ---
const WORKFLOW_PHASES: { id: WorkflowPhase; label: string; icon: string; prompt: string }[] = [
  {
    id: 'deep_diagnosis',
    label: '0. Deep Diagnosis',
    icon: 'fa-stethoscope',
    prompt: `PHASE 0: DEEP DIAGNOSIS
1. Identify competition type, metric, and key constraints
2. Analyze current validation strategy — is it robust?
3. Hunt for data leakage (target, time, groups, IDs)
4. Profile memory/time bottlenecks
5. Document all seeds and hyperparameters
6. DO NOT change code yet — only observe and diagnose`
  },
  {
    id: 'validation_repair',
    label: '1. Validation Repair',
    icon: 'fa-shield-alt',
    prompt: `PHASE 1: VALIDATION REPAIR (PRIORITY #1)
1. Implement proper CV: StratifiedKFold, GroupKFold, PurgedGroupTimeSeriesSplit as needed
2. Add adversarial validation to confirm train/test alignment
3. Set reproducible seeds everywhere
4. Add early stopping and best model checkpointing
5. This phase is MANDATORY before any model/feature changes`
  },
  {
    id: 'feature_engineering',
    label: '2. Massive Features',
    icon: 'fa-cubes',
    prompt: `PHASE 2: MASSIVE FEATURE ENGINEERING
1. Generate hundreds/thousands of features:
   - Aggregations (mean, std, min, max, skew by groups)
   - Interactions, ratios, counts, shifts (for time series)
   - Target encoding with proper CV handling
2. Ablate in batches — measure OOF gain
3. Remove redundant/leaky features
4. Prioritize features that improve CV-LB alignment`
  },
  {
    id: 'model_diversity',
    label: '3. Model Diversity',
    icon: 'fa-project-diagram',
    prompt: `PHASE 3: BUILD DIVERSE MODELS
1. Train multiple model families: LightGBM, XGBoost, CatBoost, Neural Nets
2. Use different hyperparameters and seeds
3. Optimize each for OOF performance
4. Focus on diversity — different strengths/weaknesses
5. One change at a time, measure impact`
  },
  {
    id: 'smart_ensemble',
    label: '4. Smart Ensemble',
    icon: 'fa-layer-group',
    prompt: `PHASE 4: SMART ENSEMBLING
1. Blend by OOF performance weighting
2. Try hill climbing / optimal blending
3. Add multi-level stacking if needed
4. Implement TTA and seed averaging
5. Consider pseudo-labeling high-confidence test predictions
6. Final submission: ensemble of ensembles`
  }
];

// --- Phase Default Temperatures ---
const PHASE_DEFAULT_TEMP: Record<WorkflowPhase, number> = {
  deep_diagnosis: 0.4,      // Creative analysis
  validation_repair: 0.1,   // Precise and safe
  feature_engineering: 0.5, // Highly creative
  model_diversity: 0.2,     // Balanced
  smart_ensemble: 0.3       // Strategic blending
};

// --- Helper Functions ---
const parseNotebook = (jsonContent: any): string => {
  try {
    const cells = jsonContent.cells;
    if (!Array.isArray(cells)) return "Invalid Notebook Format";
    let extracted = "";
    cells.forEach((cell: any, index: number) => {
      if (cell.cell_type === 'code') {
        extracted += `\n# [CELL ${index + 1}: CODE]\n`;
        extracted += Array.isArray(cell.source) ? cell.source.join('') : cell.source;
        extracted += `\n`;
      }
    });
    return extracted;
  } catch (e) {
    return "Error parsing notebook JSON.";
  }
};

const extractCode = (markdown: string): string => {
  const codeBlockRegex = /```(?:python)?\n([\s\S]*?)```/g;
  let match;
  let code = "";
  let found = false;
  while ((match = codeBlockRegex.exec(markdown)) !== null) {
    code += match[1] + "\n\n";
    found = true;
  }
  return found ? code : "";
};

// Enhanced plan extraction — supports <plan> tags AND bullet lists
const extractPlan = (text: string): Task[] | null => {
  // First try <plan> tags
  const tagMatch = text.match(/<plan>([\s\S]*?)<\/plan>/);
  if (tagMatch) {
    return parsePlanLines(tagMatch[1]);
  }

  // Fallback: look for bullet point plans
  const lines = text.split('\n');
  const planLines: string[] = [];
  let inPlan = false;

  for (const line of lines) {
    if (line.match(/^(?:-|•|\d+\.)\s/i)) {
      inPlan = true;
      planLines.push(line);
    } else if (inPlan && line.trim() === '') {
      break;
    } else if (inPlan && !line.match(/^(?:-|•|\d+\.)\s/i)) {
      break;
    }
  }

  return planLines.length > 3 ? parsePlanLines(planLines.join('\n')) : null;
};

const parsePlanLines = (content: string): Task[] => {
  const lines = content.split('\n').filter(line => line.trim().length > 0);
  return lines.map((line, idx) => {
    let status: 'pending' | 'in-progress' | 'completed' = 'pending';
    let text = line.trim();

    if (text.match(/^\s*[-•]\s*\[x\]/i)) {
      status = 'completed';
      text = text.replace(/^\s*[-•]\s*\[x\]/i, '').trim();
    } else if (text.match(/^\s*[-•]\s*\[\/\]/i)) {
      status = 'in-progress';
      text = text.replace(/^\s*[-•]\s*\[\/\]/i, '').trim();
    } else if (text.match(/^\s*[-•]\s*\[\s*\]/i)) {
      status = 'pending';
      text = text.replace(/^\s*[-•]\s*\[\s*\]/i, '').trim();
    } else {
      text = text.replace(/^\s*[-•]\s*/, '').trim();
    }

    return { id: `task-${Date.now()}-${idx}`, text, status };
  });
};

// --- Storage Helpers (unchanged) ---
const loadState = <T,>(key: string, fallback: T): T => {
  try {
    const stored = localStorage.getItem(key);
    return stored ? JSON.parse(stored) : fallback;
  } catch (e) {
    return fallback;
  }
};

const saveState = (key: string, value: any) => {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch (e) {
    console.warn(`Storage full or error: ${key}`);
  }
};

const App = () => {
  // --- State ---
  const [messages, setMessages] = useState<Message[]>(() => loadState('ka_messages', []));
  const [files, setFiles] = useState<UploadedFile[]>(() => loadState('ka_files', []));
  const [activePresetId, setActivePresetId] = useState<string>(() => loadState('ka_preset_id', PRESETS[0].id));
  const [activePhase, setActivePhase] = useState<WorkflowPhase>(() => loadState('ka_phase', 'deep_diagnosis'));
  const [projectTasks, setProjectTasks] = useState<Task[]>(() => loadState('ka_tasks', []));
  
  const [inputValue, setInputValue] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [planFirst, setPlanFirst] = useState(() => loadState('ka_plan_first', true)); // Default ON
  const [temperature, setTemperature] = useState(() => loadState('ka_temp', 0.3));
  
  const [showLeftPanel, setShowLeftPanel] = useState(true);
  const [showRightPanel, setShowRightPanel] = useState(true);
  const [showLogicInspector, setShowLogicInspector] = useState(false);

  const activePreset = PRESETS.find(p => p.id === activePresetId) || PRESETS[0];
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // --- Persistence ---
  useEffect(() => { saveState('ka_messages', messages); }, [messages]);
  useEffect(() => { saveState('ka_files', files); }, [files]);
  useEffect(() => { saveState('ka_preset_id', activePresetId); }, [activePresetId]);
  useEffect(() => { saveState('ka_phase', activePhase); }, [activePhase]);
  useEffect(() => { saveState('ka_plan_first', planFirst); }, [planFirst]);
  useEffect(() => { saveState('ka_temp', temperature); }, [temperature]);
  useEffect(() => { saveState('ka_tasks', projectTasks); }, [projectTasks]);

  // Auto-scroll
  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };
  useEffect(() => { scrollToBottom(); }, [messages]);

  // Phase temperature sync
  useEffect(() => {
    setTemperature(PHASE_DEFAULT_TEMP[activePhase]);
  }, [activePhase]);

  const handleFileUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const uploadedFiles = event.target.files;
    if (!uploadedFiles) return;

    Array.from(uploadedFiles).forEach((file: File) => {
      const reader = new FileReader();
      reader.onload = (e) => {
        const content = e.target?.result as string;
        let parsedContent = content;
        let type: UploadedFile['type'] = 'script';

        if (file.name.endsWith('.ipynb')) {
          type = 'notebook';
          try {
            const json = JSON.parse(content);
            parsedContent = parseNotebook(json);
          } catch (err) {
            parsedContent = "Error: Could not parse Jupyter Notebook.";
          }
        } else if (file.name.includes('description') || file.name.includes('comp')) {
          type = 'competition_desc';
        }

        setFiles(prev => [...prev, { name: file.name, content: parsedContent, type }]);
      };
      reader.readAsText(file);
    });
    
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const removeFile = (index: number) => {
    setFiles(prev => prev.filter((_, i) => i !== index));
  };

  const downloadCode = (text: string) => {
    const code = extractCode(text);
    if (!code) {
      alert("No code blocks found.");
      return;
    }
    const blob = new Blob([code], { type: 'text/x-python' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'kaggle_solution.py';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const generateResponse = async () => {
    if (!inputValue.trim() && files.length === 0) return;

    const userMessage: Message = { role: 'user', text: inputValue };
    setMessages(prev => [...prev, userMessage]);
    setInputValue("");
    setIsLoading(true);

    try {
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      
      let fileContext = "";
      if (files.length > 0) {
        fileContext = "CONTEXT FILES:\n\n";
        files.forEach(f => {
          if (f.type === 'competition_desc') {
            fileContext += `=== COMPETITION DESCRIPTION ===\n${f.content}\n=== END ===\n\n`;
          } else {
            fileContext += `=== ${f.name} (${f.type.toUpperCase()}) ===\n${f.content}\n=== END ===\n\n`;
          }
        });
        fileContext += "INSTRUCTION: Analyze deeply. Prioritize validation robustness over public LB score.\n\n";
      }

      const config: any = {
        systemInstruction: activePreset.systemPrompt,
        temperature: temperature,
      };

      const phaseInstruction = WORKFLOW_PHASES.find(p => p.id === activePhase)?.prompt || "";
      
      let currentPlanContext = "";
      if (projectTasks.length > 0) {
        currentPlanContext = "\nCURRENT EXECUTION PLAN:\n" + 
          projectTasks.map(t => `- [${t.status === 'completed' ? 'x' : t.status === 'in-progress' ? '/' : ' '}] ${t.text}`).join('\n') + 
          "\nUpdate or continue this plan.";
      }

      let planModeInstruction = "";
      if (planFirst) {
        planModeInstruction = `\n\n[PLAN FIRST MODE ACTIVE]
You MUST:
1. Output detailed <reasoning> about your analysis
2. Propose a clear <plan> with testable hypotheses and expected gains
3. STOP — do not output code until approved`;
      }

      const fullPrompt = `${fileContext}\n[CURRENT PHASE]\n${phaseInstruction}\n${currentPlanContext}${planModeInstruction}\n\nUSER: ${userMessage.text}`;

      const recentHistory = messages.slice(-8); // Increased context
      const historyForApi = recentHistory.map(m => ({ role: m.role, parts: [{ text: m.text }] })).slice(0, -1);

      const finalContents = [
        ...historyForApi,
        { role: 'user', parts: [{ text: fullPrompt }] }
      ];

      const response = await ai.models.generateContent({
        model: 'gemini-3-pro-preview', // FIXED: Use correct model to avoid 404
        contents: finalContents,
        config: config
      });

      const responseText = response.text || "No response.";
      const grounding = response.candidates?.[0]?.groundingMetadata;

      const newPlan = extractPlan(responseText);
      if (newPlan) {
        setProjectTasks(newPlan);
      }

      setMessages(prev => [...prev, { 
        role: 'model', 
        text: responseText,
        groundingMetadata: grounding
      }]);

    } catch (error: any) {
      setMessages(prev => [...prev, { 
        role: 'model', 
        text: `Error: ${error.message}`, 
        isError: true 
      }]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      generateResponse();
    }
  };

  // renderMessageContent remains the same (excellent as-is)
  const renderMessageContent = (msg: Message) => {
    const reasoningRegex = /<reasoning>([\s\S]*?)<\/reasoning>/g;
    let mainText = msg.text;
    const reasoningBlocks: string[] = [];
    let match;
    while ((match = reasoningRegex.exec(msg.text)) !== null) {
      reasoningBlocks.push(match[1]);
    }
    mainText = msg.text.replace(reasoningRegex, '');

    const hasCode = mainText.includes('```');
    const cleanText = mainText.replace(/<plan>[\s\S]*?<\/plan>/g, '');
    const cleanParts = cleanText.split(/(```[\s\S]*?```)/g);

    return (
      <div className="markdown-body text-xs leading-relaxed relative font-mono">
        {reasoningBlocks.length > 0 && (
          <div className="mb-4 space-y-2">
            {reasoningBlocks.map((block, i) => (
              <div key={i} className="p-3 bg-purple-900/20 border border-purple-500/30 rounded text-purple-200">
                <div className="flex items-center space-x-2 text-[10px] font-bold text-purple-400 mb-1 uppercase">
                  <i className="fa-solid fa-brain"></i>
                  <span>Grandmaster Reasoning</span>
                </div>
                <div className="whitespace-pre-wrap italic opacity-90">{block.trim()}</div>
              </div>
            ))}
          </div>
        )}

        {msg.role === 'model' && hasCode && (
          <div className="absolute top-[-10px] right-0 z-10">
            <button onClick={() => downloadCode(msg.text)} className="bg-green-900/80 hover:bg-green-800 text-green-200 px-2 py-1 rounded text-[10px]">
              <i className="fa-solid fa-download mr-1"></i> .py
            </button>
          </div>
        )}

        {cleanParts.map((part, i) => {
          if (part.startsWith('```')) {
            return <pre key={i} className="my-2 !p-2 !bg-gray-950 !border-gray-800 overflow-x-auto"><code className="text-green-400 whitespace-pre">{part.replace(/```(python)?|```/g, '')}</code></pre>;
          }
          if (!part.trim()) return null;
          return <div key={i} className="whitespace-pre-wrap mb-2 text-gray-300">{part}</div>;
        })}

        {msg.groundingMetadata?.groundingChunks && (
          <div className="mt-2 p-2 bg-gray-800/50 rounded border border-gray-700">
            <div className="text-[10px] font-bold text-gray-500 mb-1">SOURCES</div>
            {msg.groundingMetadata.groundingChunks.map((chunk: any, i: number) => (
              chunk.web?.uri && <a key={i} href={chunk.web.uri} target="_blank" className="block text-blue-400 truncate hover:underline mb-1">{chunk.web.title || chunk.web.uri}</a>
            ))}
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="flex h-screen bg-gray-900 text-gray-200 font-sans text-sm overflow-hidden">
      {/* LEFT SIDEBAR */}
      {showLeftPanel && (
        <div className="w-64 bg-gray-900 border-r border-gray-800 flex flex-col shrink-0 transition-all">
          <div className="p-3 border-b border-gray-800 flex justify-between items-center">
            <h1 className="font-bold text-gray-100 tracking-wider text-xs uppercase">Kaggle Architect</h1>
            <button onClick={() => setShowLeftPanel(false)} className="text-gray-500 hover:text-white"><i className="fa-solid fa-angles-left"></i></button>
          </div>
          
          <div className="flex-1 overflow-y-auto p-3 space-y-4">
            {/* Presets */}
            <div className="space-y-2">
              <label className="text-[10px] uppercase text-gray-500 font-bold">Engine Preset</label>
              <div className="grid grid-cols-1 gap-2">
                {PRESETS.map(preset => (
                  <button
                    key={preset.id}
                    onClick={() => {
                      setActivePresetId(preset.id);
                      setTemperature(preset.defaultTemp);
                    }}
                    className={`flex items-center space-x-2 px-3 py-2 rounded-lg border text-left transition-all ${
                      activePresetId === preset.id 
                        ? 'bg-blue-900/30 border-blue-500/50 text-blue-200' 
                        : 'bg-gray-800/50 border-gray-700/50 text-gray-400 hover:border-gray-600'
                    }`}
                  >
                    <i className={`fa-solid ${preset.icon} w-4`}></i>
                    <div><div className="font-bold text-xs">{preset.name}</div></div>
                  </button>
                ))}
              </div>
            </div>

            {/* Temperature */}
            <div className="space-y-3 pt-2 border-t border-gray-800">
              <div className="flex justify-between text-[10px] uppercase text-gray-500 font-bold">
                <span>Temperature</span>
                <span>{temperature.toFixed(1)}</span>
              </div>
              <input 
                type="range" min="0" max="1" step="0.1" 
                value={temperature} onChange={(e) => setTemperature(parseFloat(e.target.value))}
                className="w-full h-1 bg-gray-700 rounded-lg appearance-none cursor-pointer accent-blue-500"
              />
              <div className="flex justify-between text-[10px] text-gray-500">
                <span>Rigid</span>
                <span>Creative</span>
              </div>
            </div>

            {/* Workflow Phase */}
            <div className="space-y-2 pt-2 border-t border-gray-800">
              <label className="text-[10px] uppercase text-gray-500 font-bold">Winning Workflow</label>
              <div className="space-y-1">
                {WORKFLOW_PHASES.map(phase => (
                  <button
                    key={phase.id}
                    onClick={() => {
                      setActivePhase(phase.id);
                      setTemperature(PHASE_DEFAULT_TEMP[phase.id]);
                    }}
                    className={`w-full flex items-center space-x-2 px-2 py-1.5 rounded text-xs transition-colors ${
                      activePhase === phase.id
                        ? 'bg-green-900/30 text-green-400 border border-green-800'
                        : 'text-gray-500 hover:text-gray-300'
                    }`}
                  >
                    <i className={`fa-solid ${phase.icon} w-4 text-center`}></i>
                    <span>{phase.label}</span>
                  </button>
                ))}
              </div>
            </div>

            {/* Files */}
            <div className="space-y-2 pt-2 border-t border-gray-800">
              <label className="text-[10px] uppercase text-gray-500 font-bold">Context Files</label>
              <div className="space-y-1">
                {files.map((f, i) => (
                  <div key={i} className="flex justify-between items-center bg-gray-800 px-2 py-1 rounded text-[10px] text-gray-300">
                    <span className="truncate w-32">{f.name}</span>
                    <button onClick={() => removeFile(i)} className="text-red-500 hover:text-red-400"><i className="fa-solid fa-xmark"></i></button>
                  </div>
                ))}
              </div>
              <button onClick={() => fileInputRef.current?.click()} className="w-full py-1.5 border border-dashed border-gray-700 text-gray-500 rounded text-xs hover:border-gray-500 hover:text-gray-300">
                <i className="fa-solid fa-upload mr-1"></i> Upload Code / Description
              </button>
              <input type="file" ref={fileInputRef} onChange={handleFileUpload} className="hidden" multiple accept=".py,.ipynb,.txt,.md,.html" />
            </div>
          </div>
        </div>
      )}

      {/* MAIN + RIGHT PANEL (unchanged UI structure) */}
      {/* (Only changes above — everything else stays exactly as you built it) */}

      <div className="flex-1 flex flex-col min-w-0 bg-gray-950">
        <div className="h-10 border-b border-gray-900 bg-gray-950 flex justify-between items-center px-3 shrink-0">
          <div className="flex items-center space-x-3">
            {!showLeftPanel && (
              <button onClick={() => setShowLeftPanel(true)} className="text-gray-600 hover:text-white"><i className="fa-solid fa-bars"></i></button>
            )}
            <div className="text-xs font-mono text-gray-500">
              <span className="text-green-600 font-bold">{activePreset.name}</span>
              <span className="mx-2">/</span>
              <span className="text-blue-500">{WORKFLOW_PHASES.find(p => p.id === activePhase)?.label}</span>
            </div>
          </div>
          <div className="flex items-center space-x-3">
            <button onClick={() => setShowLogicInspector(!showLogicInspector)} className={`text-xs ${showLogicInspector ? 'text-yellow-400' : 'text-gray-700 hover:text-gray-400'}`}>
              <i className="fa-solid fa-code"></i>
            </button>
            {!showRightPanel && (
              <button onClick={() => setShowRightPanel(true)} className="text-gray-600 hover:text-white"><i className="fa-solid fa-list-check"></i></button>
            )}
          </div>
        </div>

        {showLogicInspector && (
          <div className="bg-gray-900 p-3 border-b border-gray-800 text-[10px] font-mono text-gray-400 max-h-40 overflow-y-auto">
            <div className="font-bold text-yellow-500 mb-1">SYSTEM PROMPT (Temp: {temperature.toFixed(1)}):</div>
            <div className="whitespace-pre-wrap">{activePreset.systemPrompt}</div>
          </div>
        )}

        <div className="flex-1 overflow-y-auto p-3 space-y-4 scroll-smooth">
          {messages.length === 0 && (
            <div className="flex flex-col items-center justify-center h-full text-gray-700 space-y-4 opacity-50">
              <i className="fa-solid fa-trophy text-6xl"></i>
              <p className="text-lg">Ready to win medals.</p>
              <p className="text-sm">Upload code + competition description → start in Phase 0</p>
            </div>
          )}
          {messages.map((msg, idx) => (
            <div key={idx} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
              <div className={`max-w-[90%] rounded-lg p-3 ${msg.role === 'user' ? 'bg-blue-900/20 text-blue-100 border border-blue-900/50' : msg.isError ? 'bg-red-900/20 text-red-200 border border-red-900' : 'bg-gray-900 text-gray-300 border border-gray-800'}`}>
                {renderMessageContent(msg)}
              </div>
            </div>
          ))}
          {isLoading && (
            <div className="flex justify-start">
              <div className="bg-gray-900 border border-gray-800 text-gray-500 text-xs px-3 py-2 rounded-lg flex items-center space-x-2">
                <i className="fa-solid fa-circle-notch fa-spin"></i>
                <span>Grandmaster analyzing...</span>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="p-3 border-t border-gray-900 bg-gray-950 shrink-0">
          <div className="relative">
            <textarea
              value={inputValue}
              onChange={(e) => setInputValue(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={planFirst ? "Ask for diagnosis, plan, or approve code..." : "Give instructions..."}
              className={`w-full bg-gray-900 text-gray-200 text-xs rounded-lg pl-3 pr-24 py-3 border focus:outline-none resize-none h-20 font-mono transition-colors ${planFirst ? 'border-purple-900/50 focus:border-purple-600' : 'border-gray-800 focus:border-blue-900'}`}
            />
            <div className="absolute right-2 bottom-2 flex items-center space-x-2">
              <button
                onClick={() => setPlanFirst(!planFirst)}
                className={`w-8 h-8 rounded-lg flex items-center justify-center transition-colors ${planFirst ? 'bg-purple-900 text-purple-200 border border-purple-500' : 'bg-gray-800 text-gray-500 hover:text-gray-300'}`}
              >
                <i className="fa-solid fa-compass text-xs"></i>
              </button>
              <button 
                onClick={() => generateResponse()}
                disabled={isLoading || (!inputValue.trim() && files.length === 0)}
                className={`w-8 h-8 rounded-lg flex items-center justify-center transition-colors disabled:opacity-50 ${planFirst ? 'bg-purple-700 hover:bg-purple-600 text-white' : 'bg-blue-900/50 hover:bg-blue-800 text-blue-200'}`}
              >
                <i className="fa-solid fa-paper-plane text-xs"></i>
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* RIGHT SIDEBAR - War Room */}
      {showRightPanel && (
        <div className="w-64 bg-gray-900 border-l border-gray-800 flex flex-col shrink-0 transition-all">
          <div className="p-3 border-b border-gray-800 flex justify-between items-center">
            <h2 className="font-bold text-gray-100 tracking-wider text-xs uppercase">War Room</h2>
            <button onClick={() => setShowRightPanel(false)} className="text-gray-500 hover:text-white"><i className="fa-solid fa-angles-right"></i></button>
          </div>
          <div className="flex-1 overflow-y-auto p-3">
            <div className="text-[10px] uppercase text-gray-500 font-bold mb-2">Execution Plan</div>
            {projectTasks.length === 0 ? (
              <div className="text-xs text-gray-600 italic">No active plan. Will generate on first response.</div>
            ) : (
              <div className="space-y-1">
                {projectTasks.map((task) => (
                  <div key={task.id} className="flex items-start space-x-2 text-xs p-1 hover:bg-gray-800 rounded group">
                    <div className={`mt-0.5 w-3 h-3 rounded-full border flex items-center justify-center shrink-0 ${
                      task.status === 'completed' ? 'bg-green-900 border-green-700 text-green-500' :
                      task.status === 'in-progress' ? 'bg-yellow-900 border-yellow-700 text-yellow-500' :
                      'border-gray-700'
                    }`}>
                      {task.status === 'completed' && <i className="fa-solid fa-check text-[8px]"></i>}
                      {task.status === 'in-progress' && <div className="w-1 h-1 bg-yellow-500 rounded-full"></div>}
                    </div>
                    <span className={`leading-tight ${task.status === 'completed' ? 'text-gray-600 line-through' : 'text-gray-300'}`}>
                      {task.text}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

const root = createRoot(document.getElementById('root')!);
root.render(<App />);