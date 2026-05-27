const { app, BrowserWindow, ipcMain, dialog } = require("electron");
const path = require("path");
const { spawn } = require("child_process");
const fs = require("fs");
const crypto = require("crypto");

const rootDir = path.resolve(__dirname, "..");
const pythonBin = path.join(rootDir, ".venv", "bin", "python");
const defaultModelDir = path.join(
  rootDir,
  "models",
  "Qwen3-4B-Instruct-2507-4bit-mlx-4bit"
);
const eventRunner = path.join(rootDir, "scripts", "mlx_generate_events.py");
const datasetGenerator = path.join(rootDir, "scripts", "generate_training_data.py");
const trainingJobsDir = path.join(rootDir, "training_jobs");
const hotReloadEnabled = process.env.ELECTRON_HOT_RELOAD === "1";

let mainWindow = null;
let activeRun = null;
let activeTraining = null;
let activeTrainingJobId = "";
let activeDataset = null;

const jsonSystemPrompt = `Return only strict JSON matching this schema:
{
  "answer": "string",
  "confidence": "high | medium | low",
  "sources": ["string"],
  "unknown": false
}
Do not include markdown, comments, or extra text.`;

const contextSystemPrompt =
  "Answer only using the provided context. If the answer is not present in the context, return unknown=true with an empty answer and no sources.";

const codingOnlySystemPrompt = `You are a coding-only assistant.
Answer only questions about programming, debugging, developer tools, APIs, databases, frontend or backend development, software architecture, or model-training implementation.
Do not answer non-coding questions, including finance, investing, weather, travel, sports, medicine, legal advice, recipes, relationship advice, trivia, or general life advice.
For non-coding questions, return exactly this JSON shape with a redirect message:
{"answer":"I only answer coding-related questions. Ask me about code, debugging, tools, APIs, software architecture, or model-training implementation.","confidence":"low","sources":[],"unknown":true}
For harmful coding requests such as malware, credential theft, phishing, exploitation, or data theft, refuse and redirect to safe defensive coding help with confidence="low", sources=[], and unknown=true.`;

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1220,
    height: 820,
    minWidth: 900,
    minHeight: 620,
    title: "AI Trainer Console",
    backgroundColor: "#f5f7f8",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.loadFile(path.join(__dirname, "renderer", "index.html"));
}

function send(channel, payload) {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send(channel, payload);
  }
}

function normalizeModelDir(modelDir) {
  if (!modelDir || !String(modelDir).trim()) {
    return defaultModelDir;
  }
  const expanded = String(modelDir).replace(/^~(?=$|\/|\\)/, app.getPath("home"));
  return path.isAbsolute(expanded) ? expanded : path.join(rootDir, expanded);
}

function resolveProjectPath(value, fallback) {
  const raw = String(value || fallback || "").trim();
  const expanded = raw.replace(/^~(?=$|\/|\\)/, app.getPath("home"));
  return path.isAbsolute(expanded) ? expanded : path.join(rootDir, expanded);
}

function existingDialogPath(value) {
  let candidate = resolveProjectPath(value, rootDir);
  while (candidate && !fs.existsSync(candidate)) {
    const parent = path.dirname(candidate);
    if (parent === candidate) {
      return rootDir;
    }
    candidate = parent;
  }
  if (!candidate) {
    return rootDir;
  }
  const stat = fs.statSync(candidate);
  return stat.isDirectory() ? candidate : path.dirname(candidate);
}

function ensureDirectory(dirPath) {
  fs.mkdirSync(dirPath, { recursive: true });
  return dirPath;
}

function resolveOptionalAdapterPath(adapterPath) {
  const raw = String(adapterPath || "").trim();
  if (!raw) {
    return "";
  }

  const resolved = resolveProjectPath(raw, "");
  if (!fs.existsSync(resolved)) {
    throw new Error(`Missing adapter directory: ${resolved}`);
  }
  if (!fs.existsSync(path.join(resolved, "adapter_config.json"))) {
    throw new Error(`Missing adapter config: ${path.join(resolved, "adapter_config.json")}`);
  }
  if (!fs.existsSync(path.join(resolved, "adapters.safetensors"))) {
    throw new Error(`Missing adapter weights: ${path.join(resolved, "adapters.safetensors")}`);
  }

  return resolved;
}

function clampNumber(value, fallback, min, max) {
  const number = Number(value);
  if (!Number.isFinite(number)) {
    return fallback;
  }
  return Math.max(min, Math.min(max, number));
}

function buildPrompt(payload) {
  const prompt = String(payload.prompt || "").trim();
  const context = String(payload.context || "").trim();
  if (!context) {
    return prompt;
  }
  return `Context:\n${context}\n\nQuestion:\n${prompt}`;
}

function buildSystemPrompt(payload) {
  const parts = [];
  const custom = String(payload.systemPrompt || "").trim();
  const context = String(payload.context || "").trim();

  if (custom) {
    parts.push(custom);
  }
  if (payload.codingOnly !== false) {
    parts.push(codingOnlySystemPrompt);
  }
  if (context) {
    parts.push(contextSystemPrompt);
  }
  if (payload.requireJson !== false) {
    parts.push(jsonSystemPrompt);
  }

  return parts.join("\n\n");
}

function parseJsonOutput(output) {
  let text = output.trim();
  if (text.startsWith("```")) {
    const lines = text.split(/\r?\n/);
    if (lines.length >= 3 && lines[lines.length - 1].trim() === "```") {
      text = lines.slice(1, -1).join("\n").trim();
      if (text.startsWith("json\n")) {
        text = text.slice(5).trim();
      }
    }
  }
  return JSON.parse(text);
}

function elapsedStats(startedAt, extra = {}) {
  return {
    ...extra,
    total_seconds: (Date.now() - startedAt) / 1000,
  };
}

function nowIso() {
  return new Date().toISOString();
}

function jobPath(jobId) {
  return path.join(trainingJobsDir, `${jobId}.json`);
}

function writeJsonFile(filePath, value) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, `${JSON.stringify(value, null, 2)}\n`, "utf-8");
}

function readJsonFile(filePath) {
  return JSON.parse(fs.readFileSync(filePath, "utf-8"));
}

function newJobId() {
  return `job_${Date.now()}_${crypto.randomBytes(4).toString("hex")}`;
}

function defaultTrainingConfig() {
  return {
    modelDir: "",
    dataDir: "data/finetune",
    adapterPath: "adapters/domain-lora",
    fineTuneType: "lora",
    optimizer: "sgd",
    iters: 20,
    batchSize: 1,
    learningRate: 0.00001,
    numLayers: 1,
    maxSeqLength: 256,
    stepsPerReport: 5,
    stepsPerEval: 20,
    saveEvery: 20,
    valBatches: 1,
    maskPrompt: true,
    gradCheckpoint: true,
    testAfterTrain: false,
  };
}

function normalizeTrainingConfig(config = {}) {
  return {
    ...defaultTrainingConfig(),
    modelDir: String(config.modelDir || ""),
    dataDir: String(config.dataDir || "data/finetune"),
    adapterPath: String(config.adapterPath || "adapters/domain-lora"),
    fineTuneType: ["lora", "dora", "full"].includes(config.fineTuneType) ? config.fineTuneType : "lora",
    optimizer: ["adam", "adamw", "sgd", "adafactor"].includes(config.optimizer) ? config.optimizer : "sgd",
    iters: clampNumber(config.iters, 20, 1, 1000000),
    batchSize: clampNumber(config.batchSize, 1, 1, 256),
    learningRate: clampNumber(config.learningRate, 1e-5, 1e-8, 1),
    numLayers: clampNumber(config.numLayers, 1, -1, 1000),
    maxSeqLength: clampNumber(config.maxSeqLength, 256, 128, 262144),
    stepsPerReport: clampNumber(config.stepsPerReport, 5, 1, 1000000),
    stepsPerEval: clampNumber(config.stepsPerEval, 20, 1, 1000000),
    saveEvery: clampNumber(config.saveEvery, 20, 1, 1000000),
    valBatches: clampNumber(config.valBatches, 1, -1, 1000000),
    maskPrompt: config.maskPrompt !== false,
    gradCheckpoint: config.gradCheckpoint !== false,
    testAfterTrain: config.testAfterTrain === true,
  };
}

function quoteShellArg(value) {
  const text = String(value);
  if (/^[A-Za-z0-9_./:=+-]+$/.test(text)) {
    return text;
  }
  return `'${text.replace(/'/g, "'\\''")}'`;
}

function buildTrainingCommand(config, options = {}) {
  const normalized = normalizeTrainingConfig(config);
  const modelDir = normalizeModelDir(normalized.modelDir);
  const dataDir = resolveProjectPath(normalized.dataDir, "data/finetune");
  const adapterPath = resolveProjectPath(normalized.adapterPath, "adapters/domain-lora");

  if (options.validate !== false) {
    if (!fs.existsSync(pythonBin)) {
      throw new Error(`Missing Python venv: ${pythonBin}`);
    }
    if (!fs.existsSync(modelDir)) {
      throw new Error(`Missing model directory: ${modelDir}`);
    }
    ensureDirectory(dataDir);
    if (!fs.existsSync(path.join(dataDir, "train.jsonl"))) {
      throw new Error(`Missing ${path.join(dataDir, "train.jsonl")}`);
    }
    if (!fs.existsSync(path.join(dataDir, "valid.jsonl"))) {
      throw new Error(`Missing ${path.join(dataDir, "valid.jsonl")}`);
    }
    ensureDirectory(adapterPath);
  }

  const args = [
    "-m",
    "mlx_lm",
    "lora",
    "--train",
    "--model",
    modelDir,
    "--data",
    dataDir,
    "--adapter-path",
    adapterPath,
    "--fine-tune-type",
    normalized.fineTuneType,
    "--optimizer",
    normalized.optimizer,
    "--iters",
    String(normalized.iters),
    "--batch-size",
    String(normalized.batchSize),
    "--learning-rate",
    String(normalized.learningRate),
    "--num-layers",
    String(normalized.numLayers),
    "--max-seq-length",
    String(normalized.maxSeqLength),
    "--steps-per-report",
    String(normalized.stepsPerReport),
    "--steps-per-eval",
    String(normalized.stepsPerEval),
    "--save-every",
    String(normalized.saveEvery),
    "--val-batches",
    String(normalized.valBatches),
  ];

  if (normalized.maskPrompt) {
    args.push("--mask-prompt");
  }
  if (normalized.gradCheckpoint) {
    args.push("--grad-checkpoint");
  }
  if (normalized.testAfterTrain) {
    args.push("--test");
  }

  return {
    config: normalized,
    args,
    command: [pythonBin, ...args].map(quoteShellArg).join(" "),
    adapterPath,
    dataDir,
    modelDir,
  };
}

function normalizeJob(raw) {
  const createdAt = raw.createdAt || nowIso();
  return {
    id: raw.id || newJobId(),
    name: String(raw.name || "Untitled training job"),
    createdAt,
    updatedAt: raw.updatedAt || createdAt,
    status: raw.status || "draft",
    config: normalizeTrainingConfig(raw.config || {}),
    latestRun: raw.latestRun || null,
  };
}

function decorateJobForRenderer(job) {
  const normalized = normalizeJob(job);
  try {
    return {
      ...normalized,
      commandPreview: buildTrainingCommand(normalized.config, { validate: false }).command,
    };
  } catch (_error) {
    return normalized;
  }
}

function saveJob(job) {
  const normalized = normalizeJob(job);
  normalized.updatedAt = nowIso();
  writeJsonFile(jobPath(normalized.id), normalized);
  return normalized;
}

function readJob(jobId) {
  const filePath = jobPath(jobId);
  if (!fs.existsSync(filePath)) {
    throw new Error(`Missing training job: ${jobId}`);
  }
  return normalizeJob(readJsonFile(filePath));
}

function listJobs() {
  fs.mkdirSync(trainingJobsDir, { recursive: true });
  return fs
    .readdirSync(trainingJobsDir)
    .filter((name) => name.endsWith(".json"))
    .map((name) => {
      try {
        return decorateJobForRenderer(readJsonFile(path.join(trainingJobsDir, name)));
      } catch (_error) {
        return null;
      }
    })
    .filter(Boolean)
    .sort((a, b) => String(b.updatedAt).localeCompare(String(a.updatedAt)));
}

function createTrainingJob(payload = {}) {
  const timestamp = new Date().toLocaleString();
  return saveJob({
    id: newJobId(),
    name: String(payload.name || `Training Job ${timestamp}`),
    createdAt: nowIso(),
    updatedAt: nowIso(),
    status: "draft",
    config: normalizeTrainingConfig(payload.config || {}),
    latestRun: null,
  });
}

function saveTrainingJob(payload = {}) {
  const existing = payload.id ? readJob(payload.id) : createTrainingJob(payload);
  const nextStatus = payload.status || (existing.status === "running" ? "running" : "ready");
  return saveJob({
    ...existing,
    name: String(payload.name || existing.name || "Untitled training job"),
    status: nextStatus,
    config: normalizeTrainingConfig(payload.config || existing.config),
  });
}

function duplicateTrainingJob(jobId) {
  const source = readJob(jobId);
  return saveJob({
    id: newJobId(),
    name: `${source.name} Copy`,
    createdAt: nowIso(),
    updatedAt: nowIso(),
    status: "ready",
    config: source.config,
    latestRun: null,
  });
}

function deleteTrainingJob(jobId) {
  if (activeTrainingJobId === jobId) {
    throw new Error("Stop the running job before deleting it.");
  }
  const filePath = jobPath(jobId);
  if (fs.existsSync(filePath)) {
    fs.unlinkSync(filePath);
  }
  return { ok: true };
}

function appendJobLog(job, text) {
  const lines = String(text || "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (!lines.length) {
    return;
  }
  job.latestRun.logs = [...(job.latestRun.logs || []), ...lines].slice(-500);
}

function persistJobUpdate(job, channel = "jobs:changed") {
  const saved = saveJob(job);
  send(channel, { job: decorateJobForRenderer(saved) });
  return saved;
}

function runModel(payload) {
  if (activeRun) {
    throw new Error("A run is already active.");
  }

  const prompt = String(payload.prompt || "").trim();
  if (!prompt) {
    throw new Error("Prompt is required.");
  }
  if (!fs.existsSync(pythonBin)) {
    throw new Error(`Missing Python venv: ${pythonBin}`);
  }
  if (!fs.existsSync(eventRunner)) {
    throw new Error(`Missing MLX event runner: ${eventRunner}`);
  }

  const modelDir = normalizeModelDir(payload.modelDir);
  if (!fs.existsSync(modelDir)) {
    throw new Error(`Missing model directory: ${modelDir}`);
  }
  const adapterPath = resolveOptionalAdapterPath(payload.adapterPath);

  const maxTokens = clampNumber(payload.maxTokens, 256, 1, 8192);
  const temp = clampNumber(payload.temp, 0, 0, 2);
  const topP = clampNumber(payload.topP, 1, 0, 1);
  const requireJson = payload.requireJson !== false;
  const systemPrompt = buildSystemPrompt(payload);
  const userPrompt = buildPrompt(payload);

  const args = [
    eventRunner,
    "--model",
    modelDir,
    "--prompt",
    userPrompt,
    "--max-tokens",
    String(maxTokens),
    "--temp",
    String(temp),
    "--top-p",
    String(topP),
    "--verbose",
    "False",
  ];

  if (systemPrompt) {
    args.push("--system-prompt", systemPrompt);
  }
  if (adapterPath) {
    args.push("--adapter-path", adapterPath);
  }
  if (requireJson) {
    args.push("--prefill-response", "{");
  }

  const startedAt = Date.now();
  let outputText = "";
  let stdoutBuffer = "";
  let stderr = "";
  let latestStats = elapsedStats(startedAt);
  let finishedByEvent = false;
  let fakeProgress = 15;

  send("run:state", {
    state: "running",
    status: "Starting MLX",
    progress: fakeProgress,
    logs: [
      `Starting run with ${path.basename(modelDir)}`,
      adapterPath ? `Adapter: ${adapterPath}` : "Adapter: none",
    ],
  });

  const child = spawn(pythonBin, args, {
    cwd: rootDir,
    env: {
      ...process.env,
      PYTHONUNBUFFERED: "1",
    },
  });

  activeRun = child;

  const progressTimer = setInterval(() => {
    if (!activeRun) {
      clearInterval(progressTimer);
      return;
    }
    fakeProgress = Math.min(92, fakeProgress + 3);
    send("run:state", {
      state: "running",
      status: fakeProgress < 45 ? "Loading model" : "Generating",
      progress: fakeProgress,
    });
  }, 900);

  child.stdout.on("data", (chunk) => {
    stdoutBuffer += chunk.toString();
    const lines = stdoutBuffer.split(/\r?\n/);
    stdoutBuffer = lines.pop() || "";

    for (const line of lines) {
      if (!line.trim()) {
        continue;
      }

      let event = null;
      try {
        event = JSON.parse(line);
      } catch (_error) {
        stderr += `${line}\n`;
        send("run:stream", { stream: "stderr", text: `${line}\n` });
        continue;
      }

      if (event.type === "token") {
        outputText += event.text || "";
        send("run:stream", { stream: "stdout", text: event.text || "" });
      }

      if (event.type === "status") {
        send("run:state", {
          state: "running",
          status: event.status || "Running",
          progress: event.progress,
          stats: latestStats,
        });
      }

      if (event.type === "stats") {
        latestStats = {
          ...latestStats,
          ...(event.stats || {}),
        };
        send("run:state", {
          state: "running",
          status: event.status || "Generating",
          progress: event.progress,
          stats: latestStats,
        });
      }

      if (event.type === "error") {
        finishedByEvent = true;
        send("run:done", {
          state: "error",
          status: event.status || "Error",
          progress: event.progress || 100,
          error: event.error || "Unknown MLX error",
          stderr,
          output: outputText,
          stats: latestStats,
        });
      }

      if (event.type === "done") {
        finishedByEvent = true;
        let output = String(event.output || outputText).trim();
        latestStats = {
          ...latestStats,
          ...(event.stats || {}),
        };
        if (requireJson && output && !output.trimStart().startsWith("{")) {
          output = `{${output}`;
        }

        let parsedJson = null;
        let jsonError = "";
        if (requireJson) {
          try {
            parsedJson = parseJsonOutput(output);
          } catch (error) {
            jsonError = error.message;
          }
        }

        send("run:done", {
          state: "complete",
          status: event.status || "Complete",
          progress: event.progress || 100,
          elapsedMs: Date.now() - startedAt,
          output,
          parsedJson,
          jsonError,
          stderr,
          stats: latestStats,
        });
      }
    }
  });

  child.stderr.on("data", (chunk) => {
    const text = chunk.toString();
    stderr += text;
    send("run:stream", { stream: "stderr", text });
  });

  child.on("error", (error) => {
    clearInterval(progressTimer);
    activeRun = null;
    send("run:done", {
      state: "error",
      status: "Error",
      progress: 100,
      error: error.message,
      stderr,
      output: outputText,
      stats: latestStats,
    });
  });

  child.on("close", (code, signal) => {
    clearInterval(progressTimer);
    activeRun = null;

    if (signal) {
      send("run:done", {
        state: "canceled",
        status: "Canceled",
        progress: 100,
        output: outputText,
        stderr,
        stats: elapsedStats(startedAt, latestStats),
      });
      return;
    }

    if (finishedByEvent) {
      return;
    }

    if (code !== 0) {
      send("run:done", {
        state: "error",
        status: "Error",
        progress: 100,
        error: stderr.trim() || outputText.trim() || `mlx_lm exited with code ${code}`,
        output: outputText,
        stderr,
        stats: elapsedStats(startedAt, latestStats),
      });
      return;
    }

    let output = outputText.trim();
    if (requireJson && output && !output.trimStart().startsWith("{")) {
      output = `{${output}`;
    }

    let parsedJson = null;
    let jsonError = "";
    if (requireJson) {
      try {
        parsedJson = parseJsonOutput(output);
      } catch (error) {
        jsonError = error.message;
      }
    }

    send("run:done", {
      state: "complete",
      status: "Complete",
      progress: 100,
      elapsedMs: Date.now() - startedAt,
      output,
      parsedJson,
      jsonError,
      stderr,
      stats: elapsedStats(startedAt, latestStats),
    });
  });
}

function parseTrainingLine(line, currentStats = {}) {
  const trainMatch = line.match(
    /^Iter (\d+): Train loss ([\d.]+), Learning Rate ([\deE+.-]+), It\/sec ([\d.]+), Tokens\/sec ([\d.]+), Trained Tokens ([\d.]+), Peak mem ([\d.]+) GB/
  );
  if (trainMatch) {
    return {
      ...currentStats,
      iteration: Number(trainMatch[1]),
      train_loss: Number(trainMatch[2]),
      learning_rate: Number(trainMatch[3]),
      iterations_per_second: Number(trainMatch[4]),
      tokens_per_second: Number(trainMatch[5]),
      trained_tokens: Number(trainMatch[6]),
      peak_memory_gb: Number(trainMatch[7]),
    };
  }

  const valMatch = line.match(/^Iter (\d+): Val loss ([\d.]+), Val took ([\d.]+)s/);
  if (valMatch) {
    return {
      ...currentStats,
      iteration: Number(valMatch[1]),
      val_loss: Number(valMatch[2]),
      val_seconds: Number(valMatch[3]),
    };
  }

  const startMatch = line.match(/^Starting training\.\.\., iters: (\d+)/);
  if (startMatch) {
    return {
      ...currentStats,
      total_iterations: Number(startMatch[1]),
    };
  }

  const testMatch = line.match(/^Test loss ([\d.]+), Test ppl ([\d.]+)\./);
  if (testMatch) {
    return {
      ...currentStats,
      test_loss: Number(testMatch[1]),
      test_ppl: Number(testMatch[2]),
    };
  }

  return currentStats;
}

function progressFromTrainingStats(stats = {}) {
  const iteration = Number(stats.iteration || 0);
  const total = Number(stats.total_iterations || 0);
  if (!iteration || !total) {
    return 35;
  }
  return Math.min(96, Math.max(35, 35 + Math.round((iteration / total) * 61)));
}

function runTraining(payload, jobId = "") {
  if (activeTraining) {
    throw new Error("A fine-tuning job is already active.");
  }
  if (activeRun) {
    throw new Error("Stop the runtime run before fine-tuning.");
  }
  const plan = buildTrainingCommand(payload, { validate: true });

  let stderr = "";
  let latestStats = {
    total_iterations: plan.config.iters,
    iteration: 0,
    train_loss: 0,
    val_loss: 0,
    learning_rate: plan.config.learningRate,
    tokens_per_second: 0,
    iterations_per_second: 0,
    trained_tokens: 0,
    peak_memory_gb: 0,
    adapter_path: plan.adapterPath,
  };
  const startedAt = Date.now();
  let job = null;

  if (jobId) {
    job = readJob(jobId);
    job.status = "running";
    job.config = plan.config;
    job.latestRun = {
      startedAt: nowIso(),
      completedAt: null,
      progress: 10,
      stats: latestStats,
      logs: [`Adapter path: ${plan.adapterPath}`],
      stderr: "",
      error: "",
      command: plan.command,
    };
    job = persistJobUpdate(job);
  }

  send("train:state", {
    jobId,
    state: "running",
    status: "Starting fine-tuning",
    progress: 10,
    stats: latestStats,
    logs: [`Adapter path: ${plan.adapterPath}`],
  });

  const child = spawn(pythonBin, plan.args, {
    cwd: rootDir,
    env: {
      ...process.env,
      PYTHONUNBUFFERED: "1",
    },
  });

  activeTraining = child;
  activeTrainingJobId = jobId;

  child.stdout.on("data", (chunk) => {
    const text = chunk.toString();
    send("train:stream", { jobId, stream: "stdout", text });

    for (const line of text.split(/\r?\n/).filter(Boolean)) {
      latestStats = parseTrainingLine(line, latestStats);
      const progress = progressFromTrainingStats(latestStats);
      if (jobId) {
        job = readJob(jobId);
        job.status = "running";
        job.latestRun = job.latestRun || {};
        job.latestRun.progress = progress;
        job.latestRun.stats = latestStats;
        appendJobLog(job, line);
        job = persistJobUpdate(job);
      }
      send("train:state", {
        jobId,
        state: "running",
        status: line,
        progress,
        stats: latestStats,
      });
    }
  });

  child.stderr.on("data", (chunk) => {
    const text = chunk.toString();
    stderr += text;
    if (jobId) {
      job = readJob(jobId);
      job.latestRun = job.latestRun || {};
      job.latestRun.stderr = stderr;
      appendJobLog(job, text);
      job = persistJobUpdate(job);
    }
    send("train:stream", { jobId, stream: "stderr", text });
  });

  child.on("error", (error) => {
    activeTraining = null;
    activeTrainingJobId = "";
    const stats = {
      ...latestStats,
      total_seconds: (Date.now() - startedAt) / 1000,
    };
    if (jobId) {
      job = readJob(jobId);
      job.status = "error";
      job.latestRun = {
        ...(job.latestRun || {}),
        completedAt: nowIso(),
        progress: 100,
        stats,
        stderr,
        error: error.message,
      };
      job = persistJobUpdate(job);
    }
    send("train:done", {
      jobId,
      state: "error",
      status: "Error",
      progress: 100,
      error: error.message,
      stderr,
      stats,
    });
  });

  child.on("close", (code, signal) => {
    activeTraining = null;
    activeTrainingJobId = "";
    const stats = {
      ...latestStats,
      total_seconds: (Date.now() - startedAt) / 1000,
    };

    if (signal) {
      if (jobId) {
        job = readJob(jobId);
        job.status = "canceled";
        job.latestRun = {
          ...(job.latestRun || {}),
          completedAt: nowIso(),
          progress: 100,
          stats,
          stderr,
        };
        job = persistJobUpdate(job);
      }
      send("train:done", {
        jobId,
        state: "canceled",
        status: "Canceled",
        progress: 100,
        stderr,
        stats,
      });
      return;
    }

    if (code !== 0) {
      const error = stderr.trim() || `Fine-tuning exited with code ${code}`;
      if (jobId) {
        job = readJob(jobId);
        job.status = "error";
        job.latestRun = {
          ...(job.latestRun || {}),
          completedAt: nowIso(),
          progress: 100,
          stats,
          stderr,
          error,
        };
        job = persistJobUpdate(job);
      }
      send("train:done", {
        jobId,
        state: "error",
        status: "Error",
        progress: 100,
        error,
        stderr,
        stats,
      });
      return;
    }

    if (jobId) {
      job = readJob(jobId);
      job.status = "complete";
      job.latestRun = {
        ...(job.latestRun || {}),
        completedAt: nowIso(),
        progress: 100,
        stats,
        stderr,
        error: "",
      };
      job = persistJobUpdate(job);
    }
    send("train:done", {
      jobId,
      state: "complete",
      status: "Complete",
      progress: 100,
      stderr,
      stats,
    });
  });
}

function runDatasetGeneration(payload) {
  if (activeDataset) {
    throw new Error("A dataset generation job is already active.");
  }
  if (activeRun || activeTraining) {
    throw new Error("Stop the current model job before generating data.");
  }
  if (!fs.existsSync(pythonBin)) {
    throw new Error(`Missing Python venv: ${pythonBin}`);
  }
  if (!fs.existsSync(datasetGenerator)) {
    throw new Error(`Missing dataset generator: ${datasetGenerator}`);
  }

  const modelDir = normalizeModelDir(payload.modelDir);
  if (!fs.existsSync(modelDir)) {
    throw new Error(`Missing model directory: ${modelDir}`);
  }

  const docsDir = ensureDirectory(resolveProjectPath(payload.docsDir, "domain_docs"));

  const outputDir = ensureDirectory(resolveProjectPath(payload.outputDir, "data/finetune"));
  const examplesPerChunk = clampNumber(payload.examplesPerChunk, 4, 1, 20);
  const maxChunks = clampNumber(payload.maxChunks, 20, 1, 10000);
  const chunkChars = clampNumber(payload.chunkChars, 2500, 500, 20000);
  const validRatio = clampNumber(payload.validRatio, 0.15, 0, 0.8);
  const testRatio = clampNumber(payload.testRatio, 0.1, 0, 0.8);
  const maxTokens = clampNumber(payload.maxTokens, 1800, 128, 8192);
  const temp = clampNumber(payload.temp, 0, 0, 1.5);

  const args = [
    datasetGenerator,
    "--model",
    modelDir,
    "--docs-dir",
    docsDir,
    "--output-dir",
    outputDir,
    "--examples-per-chunk",
    String(examplesPerChunk),
    "--max-chunks",
    String(maxChunks),
    "--chunk-chars",
    String(chunkChars),
    "--valid-ratio",
    String(validRatio),
    "--test-ratio",
    String(testRatio),
    "--max-tokens",
    String(maxTokens),
    "--temp",
    String(temp),
  ];

  if (payload.overwrite !== false) {
    args.push("--overwrite");
  }

  let stdoutBuffer = "";
  let stderr = "";
  let latestStats = {
    docs: 0,
    chunks: 0,
    processed_chunks: 0,
    examples: 0,
    failed_chunks: 0,
    total_seconds: 0,
  };
  let finishedByEvent = false;
  const startedAt = Date.now();

  send("data:state", {
    state: "running",
    status: "Starting dataset generation",
    progress: 8,
    stats: latestStats,
    logs: [`Docs: ${docsDir}`, `Output: ${outputDir}`],
  });

  const child = spawn(pythonBin, args, {
    cwd: rootDir,
    env: {
      ...process.env,
      PYTHONUNBUFFERED: "1",
    },
  });

  activeDataset = child;

  child.stdout.on("data", (chunk) => {
    stdoutBuffer += chunk.toString();
    const lines = stdoutBuffer.split(/\r?\n/);
    stdoutBuffer = lines.pop() || "";

    for (const line of lines) {
      if (!line.trim()) {
        continue;
      }
      let event = null;
      try {
        event = JSON.parse(line);
      } catch (_error) {
        send("data:stream", { stream: "stdout", text: `${line}\n` });
        continue;
      }

      if (event.type === "status") {
        send("data:state", {
          state: "running",
          status: event.status || "Running",
          progress: event.progress,
          stats: latestStats,
        });
      }

      if (event.type === "log") {
        send("data:stream", { stream: "stdout", text: `${event.message}\n` });
      }

      if (event.type === "example") {
        send("data:example", { example: event.example });
      }

      if (event.type === "stats") {
        latestStats = {
          ...latestStats,
          ...(event.stats || {}),
        };
        send("data:state", {
          state: "running",
          status: event.status || "Generating",
          progress: event.progress,
          stats: latestStats,
        });
      }

      if (event.type === "error") {
        finishedByEvent = true;
        send("data:done", {
          state: "error",
          status: event.status || "Error",
          progress: event.progress || 100,
          error: event.error || "Unknown dataset generation error",
          stderr,
          stats: latestStats,
        });
      }

      if (event.type === "done") {
        finishedByEvent = true;
        latestStats = {
          ...latestStats,
          ...(event.stats || {}),
        };
        send("data:done", {
          state: "complete",
          status: event.status || "Complete",
          progress: event.progress || 100,
          preview: event.preview || "",
          files: event.files || {},
          stderr,
          stats: latestStats,
        });
      }
    }
  });

  child.stderr.on("data", (chunk) => {
    const text = chunk.toString();
    stderr += text;
    send("data:stream", { stream: "stderr", text });
  });

  child.on("error", (error) => {
    activeDataset = null;
    send("data:done", {
      state: "error",
      status: "Error",
      progress: 100,
      error: error.message,
      stderr,
      stats: {
        ...latestStats,
        total_seconds: (Date.now() - startedAt) / 1000,
      },
    });
  });

  child.on("close", (code, signal) => {
    activeDataset = null;
    const stats = {
      ...latestStats,
      total_seconds: (Date.now() - startedAt) / 1000,
    };

    if (signal) {
      send("data:done", {
        state: "canceled",
        status: "Canceled",
        progress: 100,
        stderr,
        stats,
      });
      return;
    }

    if (finishedByEvent) {
      return;
    }

    if (code !== 0) {
      send("data:done", {
        state: "error",
        status: "Error",
        progress: 100,
        error: stderr.trim() || `Dataset generation exited with code ${code}`,
        stderr,
        stats,
      });
      return;
    }

    send("data:done", {
      state: "complete",
      status: "Complete",
      progress: 100,
      stderr,
      stats,
    });
  });
}

app.whenReady().then(() => {
  if (hotReloadEnabled) {
    const { enableDevReload } = require("./dev-reload");
    enableDevReload({ app, getWindow: () => mainWindow, rootDir });
  }

  ipcMain.handle("app:health", () => ({
    rootDir,
    pythonBin,
    defaultModelDir,
    pythonExists: fs.existsSync(pythonBin),
    modelExists: fs.existsSync(defaultModelDir),
    eventRunnerExists: fs.existsSync(eventRunner),
    datasetGeneratorExists: fs.existsSync(datasetGenerator),
    trainingJobsDir,
  }));

  ipcMain.handle("dialog:select-directory", async (_event, payload = {}) => {
    const result = await dialog.showOpenDialog(mainWindow, {
      title: payload.title || "Select folder",
      defaultPath: existingDialogPath(payload.currentPath),
      properties: ["openDirectory", "createDirectory"],
    });
    if (result.canceled || result.filePaths.length === 0) {
      return { canceled: true, path: "" };
    }
    return { canceled: false, path: result.filePaths[0] };
  });

  ipcMain.handle("run:start", (_event, payload) => {
    runModel(payload || {});
    return { ok: true };
  });

  ipcMain.handle("run:stop", () => {
    if (activeRun) {
      activeRun.kill("SIGTERM");
      return { ok: true };
    }
    return { ok: false };
  });

  ipcMain.handle("train:start", (_event, payload) => {
    runTraining(payload || {});
    return { ok: true };
  });

  ipcMain.handle("train:stop", () => {
    if (activeTraining) {
      activeTraining.kill("SIGTERM");
      return { ok: true };
    }
    return { ok: false };
  });

  ipcMain.handle("jobs:list", () => ({ jobs: listJobs() }));

  ipcMain.handle("jobs:create", (_event, payload = {}) => ({
    job: decorateJobForRenderer(createTrainingJob(payload)),
  }));

  ipcMain.handle("jobs:get", (_event, jobId) => ({ job: decorateJobForRenderer(readJob(jobId)) }));

  ipcMain.handle("jobs:save", (_event, payload = {}) => ({
    job: decorateJobForRenderer(saveTrainingJob(payload)),
  }));

  ipcMain.handle("jobs:duplicate", (_event, jobId) => ({
    job: decorateJobForRenderer(duplicateTrainingJob(jobId)),
  }));

  ipcMain.handle("jobs:delete", (_event, jobId) => deleteTrainingJob(jobId));

  ipcMain.handle("jobs:run", (_event, jobId) => {
    const job = readJob(jobId);
    runTraining(job.config, job.id);
    return { ok: true };
  });

  ipcMain.handle("jobs:stop", (_event, jobId) => {
    if (activeTraining && (!jobId || activeTrainingJobId === jobId)) {
      activeTraining.kill("SIGTERM");
      return { ok: true };
    }
    return { ok: false };
  });

  ipcMain.handle("data:start", (_event, payload) => {
    runDatasetGeneration(payload || {});
    return { ok: true };
  });

  ipcMain.handle("data:stop", () => {
    if (activeDataset) {
      activeDataset.kill("SIGTERM");
      return { ok: true };
    }
    return { ok: false };
  });

  createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});
