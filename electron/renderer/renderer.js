const tabs = document.querySelectorAll(".tab");
const panels = document.querySelectorAll(".tab-panel");
const pickerButtons = document.querySelectorAll(".picker-button");
const presetButtons = document.querySelectorAll(".preset-button");

const newJobButton = document.querySelector("#newJobButton");
const jobCount = document.querySelector("#jobCount");
const jobsList = document.querySelector("#jobsList");
const jobDetail = document.querySelector("#jobDetail");
const selectedJobName = document.querySelector("#selectedJobName");
const selectedJobStatus = document.querySelector("#selectedJobStatus");
const selectedJobUpdated = document.querySelector("#selectedJobUpdated");
const openJobButton = document.querySelector("#openJobButton");
const runJobButton = document.querySelector("#runJobButton");
const stopJobButton = document.querySelector("#stopJobButton");
const duplicateJobButton = document.querySelector("#duplicateJobButton");
const deleteJobButton = document.querySelector("#deleteJobButton");
const jobProgressBar = document.querySelector("#jobProgressBar");
const jobIteration = document.querySelector("#jobIteration");
const jobTrainLoss = document.querySelector("#jobTrainLoss");
const jobValLoss = document.querySelector("#jobValLoss");
const jobTestLoss = document.querySelector("#jobTestLoss");
const jobTokensSec = document.querySelector("#jobTokensSec");
const jobPeakMemory = document.querySelector("#jobPeakMemory");
const jobElapsed = document.querySelector("#jobElapsed");
const jobAdapter = document.querySelector("#jobAdapter");
const jobRunStatus = document.querySelector("#jobRunStatus");
const jobLogs = document.querySelector("#jobLogs");
const jobCommandStatus = document.querySelector("#jobCommandStatus");
const jobCommand = document.querySelector("#jobCommand");

const form = document.querySelector("#runForm");
const promptInput = document.querySelector("#prompt");
const contextInput = document.querySelector("#context");
const systemPromptInput = document.querySelector("#systemPrompt");
const maxTokensInput = document.querySelector("#maxTokens");
const tempInput = document.querySelector("#temp");
const topPInput = document.querySelector("#topP");
const requireJsonInput = document.querySelector("#requireJson");
const codingOnlyInput = document.querySelector("#codingOnly");
const modelDirInput = document.querySelector("#modelDir");
const runtimeAdapterPath = document.querySelector("#runtimeAdapterPath");
const runButton = document.querySelector("#runButton");
const stopButton = document.querySelector("#stopButton");
const clearButton = document.querySelector("#clearButton");
const copyOutputButton = document.querySelector("#copyOutput");
const runtimePath = document.querySelector("#runtimePath");
const healthBadge = document.querySelector("#healthBadge");
const monitor = document.querySelector("#monitor");
const runState = document.querySelector("#runState");
const runStatus = document.querySelector("#runStatus");
const progressBar = document.querySelector("#progressBar");
const progressText = document.querySelector("#progressText");
const output = document.querySelector("#output");
const jsonOutput = document.querySelector("#jsonOutput");
const jsonStatus = document.querySelector("#jsonStatus");
const logs = document.querySelector("#logs");
const elapsed = document.querySelector("#elapsed");
const promptTokens = document.querySelector("#promptTokens");
const promptTps = document.querySelector("#promptTps");
const generationTokens = document.querySelector("#generationTokens");
const generationTps = document.querySelector("#generationTps");
const peakMemory = document.querySelector("#peakMemory");
const loadTime = document.querySelector("#loadTime");
const totalTime = document.querySelector("#totalTime");
const finishReason = document.querySelector("#finishReason");

const trainForm = document.querySelector("#trainForm");
const jobName = document.querySelector("#jobName");
const trainModelDir = document.querySelector("#trainModelDir");
const trainDataDir = document.querySelector("#trainDataDir");
const adapterPath = document.querySelector("#adapterPath");
const fineTuneType = document.querySelector("#fineTuneType");
const optimizer = document.querySelector("#optimizer");
const trainIters = document.querySelector("#trainIters");
const batchSize = document.querySelector("#batchSize");
const learningRate = document.querySelector("#learningRate");
const numLayers = document.querySelector("#numLayers");
const maxSeqLength = document.querySelector("#maxSeqLength");
const stepsPerReport = document.querySelector("#stepsPerReport");
const stepsPerEval = document.querySelector("#stepsPerEval");
const saveEvery = document.querySelector("#saveEvery");
const valBatches = document.querySelector("#valBatches");
const maskPrompt = document.querySelector("#maskPrompt");
const gradCheckpoint = document.querySelector("#gradCheckpoint");
const testAfterTrain = document.querySelector("#testAfterTrain");
const trainButton = document.querySelector("#trainButton");
const saveRunJobButton = document.querySelector("#saveRunJobButton");
const stopTrainButton = document.querySelector("#stopTrainButton");
const clearTrainButton = document.querySelector("#clearTrainButton");
const trainMonitor = document.querySelector("#trainMonitor");
const trainState = document.querySelector("#trainState");
const trainStatus = document.querySelector("#trainStatus");
const trainProgressBar = document.querySelector("#trainProgressBar");
const trainProgressText = document.querySelector("#trainProgressText");
const trainIteration = document.querySelector("#trainIteration");
const trainLoss = document.querySelector("#trainLoss");
const valLoss = document.querySelector("#valLoss");
const trainTokensSec = document.querySelector("#trainTokensSec");
const trainIterSec = document.querySelector("#trainIterSec");
const trainedTokens = document.querySelector("#trainedTokens");
const trainPeakMemory = document.querySelector("#trainPeakMemory");
const trainTotalTime = document.querySelector("#trainTotalTime");
const trainElapsed = document.querySelector("#trainElapsed");
const trainLogs = document.querySelector("#trainLogs");
const adapterStatus = document.querySelector("#adapterStatus");
const adapterOutput = document.querySelector("#adapterOutput");
const presetStatus = document.querySelector("#presetStatus");

const dataForm = document.querySelector("#dataForm");
const dataModelDir = document.querySelector("#dataModelDir");
const docsDir = document.querySelector("#docsDir");
const outputDataDir = document.querySelector("#outputDataDir");
const examplesPerChunk = document.querySelector("#examplesPerChunk");
const maxChunks = document.querySelector("#maxChunks");
const chunkChars = document.querySelector("#chunkChars");
const validRatio = document.querySelector("#validRatio");
const testRatio = document.querySelector("#testRatio");
const dataMaxTokens = document.querySelector("#dataMaxTokens");
const dataTemp = document.querySelector("#dataTemp");
const overwriteData = document.querySelector("#overwriteData");
const generateDataButton = document.querySelector("#generateDataButton");
const stopDataButton = document.querySelector("#stopDataButton");
const clearDataButton = document.querySelector("#clearDataButton");
const dataMonitor = document.querySelector("#dataMonitor");
const dataState = document.querySelector("#dataState");
const dataStatus = document.querySelector("#dataStatus");
const dataProgressBar = document.querySelector("#dataProgressBar");
const dataProgressText = document.querySelector("#dataProgressText");
const dataDocs = document.querySelector("#dataDocs");
const dataChunks = document.querySelector("#dataChunks");
const dataProcessed = document.querySelector("#dataProcessed");
const dataExamples = document.querySelector("#dataExamples");
const dataTrainCount = document.querySelector("#dataTrainCount");
const dataValidCount = document.querySelector("#dataValidCount");
const dataTestCount = document.querySelector("#dataTestCount");
const dataTotalTime = document.querySelector("#dataTotalTime");
const dataPreviewStatus = document.querySelector("#dataPreviewStatus");
const dataPreview = document.querySelector("#dataPreview");
const dataFilesStatus = document.querySelector("#dataFilesStatus");
const dataFiles = document.querySelector("#dataFiles");
const dataElapsed = document.querySelector("#dataElapsed");
const dataLogs = document.querySelector("#dataLogs");

let currentStdout = "";
let currentStderr = "";
let startedAt = 0;
let timer = 0;
let lastLoggedStatsToken = -1;
let trainStartedAt = 0;
let trainTimer = 0;
let dataStartedAt = 0;
let dataTimer = 0;
let dataPreviewRows = [];
let jobs = [];
let selectedJobId = "";
let editingJobId = "";

const fieldHelp = {
  prompt: "The user question or instruction sent to the model.",
  context: "Domain text to include with the prompt. Use this for manual RAG/context tests.",
  systemPrompt: "Extra rules for the model, such as tone, JSON behavior, or domain restrictions.",
  maxTokens: "Maximum number of tokens the model can generate for this answer.",
  temp: "Controls randomness. Use 0 for strict JSON and repeatable domain answers.",
  topP: "Limits token choices by probability mass. Keep 1.0 for deterministic strict output.",
  requireJson: "Adds strict JSON instructions and validates the model output as JSON.",
  codingOnly: "Restricts runtime answers to coding-related questions and redirects non-coding requests.",
  modelDir: "Folder containing the local MLX model files, tokenizer, and config.",
  runtimeAdapterPath: "Optional LoRA or DoRA adapter folder to apply while running the base model.",
  dataModelDir: "Model used to generate training examples from your docs.",
  docsDir: "Folder containing source .md or .txt domain documents.",
  outputDataDir: "Folder where generated train, valid, and test JSONL files are written.",
  examplesPerChunk: "How many training examples to draft from each document chunk.",
  maxChunks: "Maximum number of document chunks to process in one generation run.",
  chunkChars: "Approximate character size of each document chunk.",
  validRatio: "Share of generated examples reserved for validation.",
  testRatio: "Share of generated examples reserved for final testing.",
  dataMaxTokens: "Maximum tokens allowed when the model drafts examples for one chunk.",
  dataTemp: "Randomness for data generation. Use 0 for more stable examples.",
  overwriteData: "Replace existing train.jsonl, valid.jsonl, and test.jsonl files.",
  jobName: "Saved training job name shown on the jobs page.",
  trainModelDir: "Base model to fine-tune with LoRA, DoRA, or full training.",
  trainDataDir: "Folder containing train.jsonl and valid.jsonl for fine-tuning.",
  adapterPath: "Folder where trained adapter weights and config are saved.",
  fineTuneType: "Training method. LoRA is the safest first choice for local fine-tuning.",
  optimizer: "Algorithm used to update trainable weights during fine-tuning.",
  trainIters: "Number of training iterations to run.",
  batchSize: "Number of examples processed per training step. Use 1 first on local hardware.",
  learningRate: "How strongly training updates the adapter. Smaller is safer.",
  numLayers: "How many final model layers to fine-tune. -1 means all layers.",
  maxSeqLength: "Maximum token length for training examples.",
  stepsPerReport: "How often training loss and speed are reported.",
  stepsPerEval: "How often validation loss is measured.",
  saveEvery: "How often adapter checkpoints are saved.",
  valBatches: "Number of validation batches to evaluate. -1 uses the full validation set.",
  maskPrompt: "Train only on the assistant answer, not on copying the user prompt.",
  gradCheckpoint: "Save memory by recomputing some training activations. Slower but safer.",
  testAfterTrain: "Run evaluation on test.jsonl after training completes.",
};

const helpTooltip = document.createElement("div");
helpTooltip.className = "help-tooltip";
document.body.appendChild(helpTooltip);

const trainingPresets = {
  "m1-safe": {
    label: "M1 Safe",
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
    testAfterTrain: false,
  },
  "m1-plus": {
    label: "M1 +1",
    optimizer: "adam",
    iters: 100,
    batchSize: 1,
    learningRate: 0.00001,
    numLayers: 2,
    maxSeqLength: 256,
    stepsPerReport: 10,
    stepsPerEval: 50,
    saveEvery: 50,
    valBatches: 1,
    testAfterTrain: true,
  },
  "m1-strong": {
    label: "M1 +2",
    optimizer: "adam",
    iters: 200,
    batchSize: 1,
    learningRate: 0.00001,
    numLayers: 4,
    maxSeqLength: 512,
    stepsPerReport: 10,
    stepsPerEval: 50,
    saveEvery: 50,
    valBatches: 1,
    testAfterTrain: true,
  },
  "m4-safe": {
    label: "M4 Safe",
    optimizer: "adam",
    iters: 100,
    batchSize: 1,
    learningRate: 0.00001,
    numLayers: 4,
    maxSeqLength: 512,
    stepsPerReport: 10,
    stepsPerEval: 50,
    saveEvery: 50,
    valBatches: 1,
    testAfterTrain: true,
  },
  "m4-plus": {
    label: "M4 +1",
    optimizer: "adam",
    iters: 300,
    batchSize: 1,
    learningRate: 0.00001,
    numLayers: 6,
    maxSeqLength: 512,
    stepsPerReport: 10,
    stepsPerEval: 50,
    saveEvery: 50,
    valBatches: 1,
    testAfterTrain: true,
  },
  "m4-strong": {
    label: "M4 +2",
    optimizer: "adam",
    iters: 600,
    batchSize: 1,
    learningRate: 0.00001,
    numLayers: 8,
    maxSeqLength: 512,
    stepsPerReport: 20,
    stepsPerEval: 100,
    saveEvery: 100,
    valBatches: 1,
    testAfterTrain: true,
  },
};

function hideHelpTooltip() {
  helpTooltip.classList.remove("visible");
  helpTooltip.textContent = "";
  helpTooltip.style.left = "0";
  helpTooltip.style.top = "0";
  helpTooltip.style.visibility = "visible";
}

function showHelpTooltip(button) {
  helpTooltip.textContent = button.dataset.tooltip || "";
  helpTooltip.style.left = "0";
  helpTooltip.style.top = "0";
  helpTooltip.style.visibility = "hidden";
  helpTooltip.classList.add("visible");

  const buttonRect = button.getBoundingClientRect();
  const tooltipRect = helpTooltip.getBoundingClientRect();
  const margin = 8;
  const centeredLeft = buttonRect.left + buttonRect.width / 2 - tooltipRect.width / 2;
  const left = Math.max(margin, Math.min(centeredLeft, window.innerWidth - tooltipRect.width - margin));
  let top = buttonRect.top - tooltipRect.height - margin;

  if (top < margin) {
    top = buttonRect.bottom + margin;
  }

  helpTooltip.style.left = `${left}px`;
  helpTooltip.style.top = `${top}px`;
  helpTooltip.style.visibility = "visible";
}

function applyFieldHelp() {
  for (const [id, helpText] of Object.entries(fieldHelp)) {
    const input = document.querySelector(`#${id}`);
    const field = input?.closest(".field, .toggle");
    const labelText = field?.querySelector(":scope > span");
    if (!field || !labelText || field.querySelector(".help-button")) {
      continue;
    }

    const row = document.createElement("span");
    row.className = "label-row";
    field.insertBefore(row, labelText);
    row.appendChild(labelText);

    const help = document.createElement("button");
    help.className = "help-button";
    help.type = "button";
    help.textContent = "?";
    help.dataset.tooltip = helpText;
    help.setAttribute("aria-label", helpText);
    help.addEventListener("mouseenter", () => showHelpTooltip(help));
    help.addEventListener("mouseleave", hideHelpTooltip);
    help.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
    });
    row.appendChild(help);
  }
}

function applyTrainingPreset(presetId) {
  const preset = trainingPresets[presetId];
  if (!preset) {
    return;
  }

  fineTuneType.value = "lora";
  optimizer.value = preset.optimizer;
  trainIters.value = preset.iters;
  batchSize.value = preset.batchSize;
  learningRate.value = preset.learningRate;
  numLayers.value = preset.numLayers;
  maxSeqLength.value = preset.maxSeqLength;
  stepsPerReport.value = preset.stepsPerReport;
  stepsPerEval.value = preset.stepsPerEval;
  saveEvery.value = preset.saveEvery;
  valBatches.value = preset.valBatches;
  maskPrompt.checked = true;
  gradCheckpoint.checked = true;
  testAfterTrain.checked = preset.testAfterTrain;

  for (const button of presetButtons) {
    button.classList.toggle("active", button.dataset.preset === presetId);
  }
  presetStatus.textContent = preset.label;
}

function fillTrainingForm(job) {
  const config = job?.config || {};
  jobName.value = job?.name || "Coding-only LoRA";
  trainModelDir.value = config.modelDir || "";
  trainDataDir.value = config.dataDir || "data/finetune";
  adapterPath.value = config.adapterPath || "adapters/domain-lora";
  fineTuneType.value = config.fineTuneType || "lora";
  optimizer.value = config.optimizer || "sgd";
  trainIters.value = config.iters ?? 20;
  batchSize.value = config.batchSize ?? 1;
  learningRate.value = config.learningRate ?? 0.00001;
  numLayers.value = config.numLayers ?? 1;
  maxSeqLength.value = config.maxSeqLength ?? 256;
  stepsPerReport.value = config.stepsPerReport ?? 5;
  stepsPerEval.value = config.stepsPerEval ?? 20;
  saveEvery.value = config.saveEvery ?? 20;
  valBatches.value = config.valBatches ?? 1;
  maskPrompt.checked = config.maskPrompt !== false;
  gradCheckpoint.checked = config.gradCheckpoint !== false;
  testAfterTrain.checked = config.testAfterTrain === true;
  presetStatus.textContent = "Manual";
  for (const button of presetButtons) {
    button.classList.remove("active");
  }
}

function statusLabel(status) {
  return String(status || "draft").replace(/^./, (char) => char.toUpperCase());
}

function statusClass(status) {
  return `status-${String(status || "draft").replace(/[^a-z0-9-]/gi, "").toLowerCase()}`;
}

function formatDate(value) {
  if (!value) {
    return "-";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "-";
  }
  return date.toLocaleString();
}

function renderJobsList() {
  jobCount.textContent = jobs.length === 1 ? "1 job" : `${jobs.length} jobs`;
  jobsList.textContent = "";

  if (!jobs.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No saved jobs yet.";
    jobsList.appendChild(empty);
    return;
  }

  for (const job of jobs) {
    const stats = job.latestRun?.stats || {};
    const card = document.createElement("button");
    card.type = "button";
    card.className = `job-card ${selectedJobId === job.id ? "active" : ""}`;
    card.dataset.jobId = job.id;

    const title = document.createElement("strong");
    title.textContent = job.name;
    const meta = document.createElement("span");
    meta.textContent = `${statusLabel(job.status)} - ${job.config?.adapterPath || "adapters/domain-lora"}`;
    const configSummary = document.createElement("small");
    configSummary.textContent = `model ${job.config?.modelDir || "default"} - data ${job.config?.dataDir || "data/finetune"}`;
    const losses = document.createElement("small");
    losses.textContent = `loss ${formatNumber(stats.train_loss, 3)} / val ${formatNumber(stats.val_loss, 3)} / test ${formatNumber(stats.test_loss, 3)} - elapsed ${
      stats.total_seconds ? `${formatNumber(stats.total_seconds, 1)}s` : "-"
    }`;
    const updated = document.createElement("small");
    updated.textContent = `updated ${formatDate(job.updatedAt)}`;

    card.append(title, meta, configSummary, losses, updated);
    if (job.latestRun?.error) {
      const error = document.createElement("small");
      error.className = "job-error";
      error.textContent = `last error ${job.latestRun.error}`;
      card.appendChild(error);
    }
    card.addEventListener("click", () => selectJob(job.id));
    jobsList.appendChild(card);
  }
}

function renderSelectedJob() {
  const job = jobs.find((item) => item.id === selectedJobId);
  const hasJob = Boolean(job);
  jobDetail.classList.remove(
    "status-draft",
    "status-ready",
    "status-running",
    "status-complete",
    "status-error",
    "status-canceled"
  );
  openJobButton.disabled = !hasJob || job.status === "running";
  runJobButton.disabled = !hasJob || job.status === "running";
  stopJobButton.disabled = !hasJob || job.status !== "running";
  duplicateJobButton.disabled = !hasJob;
  deleteJobButton.disabled = !hasJob || job.status === "running";
  runJobButton.textContent = hasJob && ["complete", "error", "canceled"].includes(job.status) ? "Retry" : "Run";

  if (!job) {
    selectedJobName.textContent = "Select a job";
    selectedJobStatus.textContent = "Create or open a saved training job.";
    selectedJobUpdated.textContent = "-";
    jobProgressBar.value = 0;
    jobIteration.textContent = "-";
    jobTrainLoss.textContent = "-";
    jobValLoss.textContent = "-";
    jobTestLoss.textContent = "-";
    jobTokensSec.textContent = "-";
    jobPeakMemory.textContent = "-";
    jobElapsed.textContent = "-";
    jobAdapter.textContent = "-";
    jobRunStatus.textContent = "Waiting";
    jobLogs.textContent = "";
    jobCommand.textContent = "";
    jobCommandStatus.textContent = "Saved job";
    return;
  }

  jobDetail.classList.add(statusClass(job.status));
  const latestRun = job.latestRun || {};
  const stats = latestRun.stats || {};
  const total = Number(stats.total_iterations || 0);
  const iteration = Number(stats.iteration || 0);

  selectedJobName.textContent = job.name;
  selectedJobStatus.textContent = statusLabel(job.status);
  selectedJobUpdated.textContent = formatDate(job.updatedAt);
  jobProgressBar.value = Math.max(0, Math.min(100, Number(latestRun.progress || 0)));
  jobIteration.textContent = total ? `${formatInteger(iteration)} / ${formatInteger(total)}` : formatInteger(iteration);
  jobTrainLoss.textContent = formatNumber(stats.train_loss, 3);
  jobValLoss.textContent = formatNumber(stats.val_loss, 3);
  jobTestLoss.textContent = formatNumber(stats.test_loss, 3);
  jobTokensSec.textContent = formatNumber(stats.tokens_per_second, 1);
  jobPeakMemory.textContent = stats.peak_memory_gb ? `${formatNumber(stats.peak_memory_gb, 2)} GB` : "-";
  jobElapsed.textContent = stats.total_seconds ? `${formatNumber(stats.total_seconds, 1)}s` : "-";
  jobAdapter.textContent = stats.adapter_path || job.config?.adapterPath || "-";
  jobRunStatus.textContent = latestRun.error ? "Error" : statusLabel(job.status);
  const logText = (latestRun.logs || []).join("\n");
  jobLogs.textContent = latestRun.error ? `${latestRun.error}\n\n${logText}`.trim() : logText;
  jobCommand.textContent = latestRun.command || job.commandPreview || "";
  jobCommandStatus.textContent = latestRun.command ? "Latest run" : "Preview";
}

function selectJob(jobId) {
  selectedJobId = jobId || "";
  renderJobsList();
  renderSelectedJob();
}

async function loadJobs(selectId = selectedJobId) {
  const result = await window.trainer.listJobs();
  jobs = result.jobs || [];
  if (selectId && jobs.some((job) => job.id === selectId)) {
    selectedJobId = selectId;
  } else {
    selectedJobId = jobs[0]?.id || "";
  }
  renderJobsList();
  renderSelectedJob();
}

async function openJobEditor(jobId) {
  const result = await window.trainer.getJob(jobId);
  editingJobId = result.job.id;
  fillTrainingForm(result.job);
  resetTraining();
  showTab("modelTab");
}

function showTab(tabId) {
  for (const tab of tabs) {
    tab.classList.toggle("active", tab.dataset.tab === tabId);
  }
  for (const panel of panels) {
    panel.classList.toggle("active", panel.id === tabId);
  }
}

function addLog(target, message) {
  if (!message) {
    return;
  }
  const stamped = `[${new Date().toLocaleTimeString()}] ${message}`;
  target.textContent = target.textContent ? `${target.textContent}\n${stamped}` : stamped;
  target.scrollTop = target.scrollHeight;
}

function setProgress(bar, label, value) {
  const progress = Math.max(0, Math.min(100, Number(value || 0)));
  bar.value = progress;
  label.textContent = `${Math.round(progress)}%`;
}

function setBusy(isBusy) {
  runButton.disabled = isBusy;
  stopButton.disabled = !isBusy;
}

function setTrainingBusy(isBusy) {
  trainButton.disabled = isBusy;
  saveRunJobButton.disabled = isBusy;
  stopTrainButton.disabled = !isBusy;
}

function setDataBusy(isBusy) {
  generateDataButton.disabled = isBusy;
  stopDataButton.disabled = !isBusy;
}

function setRunState(state, status, progress) {
  monitor.classList.remove("state-running", "state-error", "state-canceled");
  if (state) {
    monitor.classList.add(`state-${state}`);
    runState.textContent = state;
  }
  if (status) {
    runStatus.textContent = status;
  }
  if (progress !== undefined) {
    setProgress(progressBar, progressText, progress);
  }
}

function setTrainState(state, status, progress) {
  trainMonitor.classList.remove("state-running", "state-error", "state-canceled");
  if (state) {
    trainMonitor.classList.add(`state-${state}`);
    trainState.textContent = state;
  }
  if (status) {
    trainStatus.textContent = status;
  }
  if (progress !== undefined) {
    setProgress(trainProgressBar, trainProgressText, progress);
  }
}

function setDataState(state, status, progress) {
  dataMonitor.classList.remove("state-running", "state-error", "state-canceled");
  if (state) {
    dataMonitor.classList.add(`state-${state}`);
    dataState.textContent = state;
  }
  if (status) {
    dataStatus.textContent = status;
  }
  if (progress !== undefined) {
    setProgress(dataProgressBar, dataProgressText, progress);
  }
}

function formatNumber(value, digits = 1) {
  const number = Number(value);
  if (!Number.isFinite(number) || number <= 0) {
    return "-";
  }
  return number.toFixed(digits);
}

function formatInteger(value) {
  const number = Number(value);
  if (!Number.isFinite(number) || number < 0) {
    return "-";
  }
  return String(Math.round(number));
}

function renderStats(stats = {}) {
  promptTokens.textContent = formatInteger(stats.prompt_tokens);
  promptTps.textContent = formatNumber(stats.prompt_tps, 1);
  generationTokens.textContent = formatInteger(stats.generation_tokens);
  generationTps.textContent = formatNumber(stats.generation_tps, 1);
  peakMemory.textContent = stats.peak_memory_gb ? `${formatNumber(stats.peak_memory_gb, 2)} GB` : "-";
  loadTime.textContent = stats.load_seconds ? `${formatNumber(stats.load_seconds, 2)}s` : "-";
  totalTime.textContent = stats.total_seconds ? `${formatNumber(stats.total_seconds, 2)}s` : "-";
  finishReason.textContent = stats.finish_reason || "-";
}

function renderTrainingStats(stats = {}) {
  const total = Number(stats.total_iterations || 0);
  const iteration = Number(stats.iteration || 0);
  trainIteration.textContent = total ? `${formatInteger(iteration)} / ${formatInteger(total)}` : formatInteger(iteration);
  trainLoss.textContent = formatNumber(stats.train_loss, 3);
  valLoss.textContent = formatNumber(stats.val_loss, 3);
  trainTokensSec.textContent = formatNumber(stats.tokens_per_second, 1);
  trainIterSec.textContent = formatNumber(stats.iterations_per_second, 2);
  trainedTokens.textContent = formatInteger(stats.trained_tokens);
  trainPeakMemory.textContent = stats.peak_memory_gb ? `${formatNumber(stats.peak_memory_gb, 2)} GB` : "-";
  trainTotalTime.textContent = stats.total_seconds ? `${formatNumber(stats.total_seconds, 1)}s` : "-";
  if (stats.adapter_path) {
    adapterOutput.textContent = stats.adapter_path;
  }
}

function renderDataStats(stats = {}) {
  dataDocs.textContent = formatInteger(stats.docs);
  dataChunks.textContent = formatInteger(stats.chunks);
  const processed = Number(stats.processed_chunks || 0);
  const chunks = Number(stats.chunks || 0);
  dataProcessed.textContent = chunks ? `${formatInteger(processed)} / ${formatInteger(chunks)}` : formatInteger(processed);
  dataExamples.textContent = formatInteger(stats.examples);
  dataTrainCount.textContent = formatInteger(stats.train_examples);
  dataValidCount.textContent = formatInteger(stats.valid_examples);
  dataTestCount.textContent = formatInteger(stats.test_examples);
  dataTotalTime.textContent = stats.total_seconds ? `${formatNumber(stats.total_seconds, 1)}s` : "-";
}

function summarizeStats(stats = {}) {
  return `Stats: prompt=${formatInteger(stats.prompt_tokens)} tokens, generated=${formatInteger(stats.generation_tokens)} tokens, gen=${formatNumber(stats.generation_tps, 1)} tok/s, peak=${stats.peak_memory_gb ? `${formatNumber(stats.peak_memory_gb, 2)} GB` : "-"}`;
}

function summarizeTrainingStats(stats = {}) {
  return `Stats: iter=${formatInteger(stats.iteration)}/${formatInteger(stats.total_iterations)}, loss=${formatNumber(stats.train_loss, 3)}, val=${formatNumber(stats.val_loss, 3)}, tok/s=${formatNumber(stats.tokens_per_second, 1)}, peak=${stats.peak_memory_gb ? `${formatNumber(stats.peak_memory_gb, 2)} GB` : "-"}`;
}

function summarizeDataStats(stats = {}) {
  return `Stats: docs=${formatInteger(stats.docs)}, chunks=${formatInteger(stats.processed_chunks)}/${formatInteger(stats.chunks)}, examples=${formatInteger(stats.examples)}, failed=${formatInteger(stats.failed_chunks)}`;
}

function resetRun() {
  currentStdout = "";
  currentStderr = "";
  window.clearInterval(timer);
  startedAt = 0;
  lastLoggedStatsToken = -1;
  monitor.className = "panel monitor";
  runState.textContent = "Idle";
  runStatus.textContent = "Ready";
  output.textContent = "";
  jsonOutput.textContent = "";
  jsonStatus.textContent = "Waiting";
  logs.textContent = "";
  elapsed.textContent = "No run yet";
  renderStats();
  setProgress(progressBar, progressText, 0);
  setBusy(false);
}

function resetTraining() {
  window.clearInterval(trainTimer);
  trainStartedAt = 0;
  trainMonitor.className = "panel monitor";
  trainState.textContent = "Idle";
  trainStatus.textContent = "Ready";
  trainLogs.textContent = "";
  trainElapsed.textContent = "No run yet";
  adapterStatus.textContent = "Waiting";
  adapterOutput.textContent = "";
  renderTrainingStats();
  setProgress(trainProgressBar, trainProgressText, 0);
  setTrainingBusy(false);
}

function resetDataGeneration() {
  window.clearInterval(dataTimer);
  dataStartedAt = 0;
  dataPreviewRows = [];
  dataMonitor.className = "panel monitor";
  dataState.textContent = "Idle";
  dataStatus.textContent = "Ready";
  dataLogs.textContent = "";
  dataPreview.textContent = "";
  dataFiles.textContent = "";
  dataPreviewStatus.textContent = "Waiting";
  dataFilesStatus.textContent = "Waiting";
  dataElapsed.textContent = "No run yet";
  renderDataStats();
  setProgress(dataProgressBar, dataProgressText, 0);
  setDataBusy(false);
}

function runPayload() {
  return {
    prompt: promptInput.value,
    context: contextInput.value,
    systemPrompt: systemPromptInput.value,
    maxTokens: Number(maxTokensInput.value || 256),
    temp: Number(tempInput.value || 0),
    topP: Number(topPInput.value || 1),
    requireJson: requireJsonInput.checked,
    codingOnly: codingOnlyInput.checked,
    modelDir: modelDirInput.value,
    adapterPath: runtimeAdapterPath.value,
  };
}

function trainingPayload() {
  return {
    modelDir: trainModelDir.value,
    dataDir: trainDataDir.value,
    adapterPath: adapterPath.value,
    fineTuneType: fineTuneType.value,
    optimizer: optimizer.value,
    iters: Number(trainIters.value || 20),
    batchSize: Number(batchSize.value || 1),
    learningRate: Number(learningRate.value || 0.00001),
    numLayers: Number(numLayers.value || 1),
    maxSeqLength: Number(maxSeqLength.value || 256),
    stepsPerReport: Number(stepsPerReport.value || 5),
    stepsPerEval: Number(stepsPerEval.value || 20),
    saveEvery: Number(saveEvery.value || 20),
    valBatches: Number(valBatches.value || 1),
    maskPrompt: maskPrompt.checked,
    gradCheckpoint: gradCheckpoint.checked,
    testAfterTrain: testAfterTrain.checked,
  };
}

function dataPayload() {
  return {
    modelDir: dataModelDir.value,
    docsDir: docsDir.value,
    outputDir: outputDataDir.value,
    examplesPerChunk: Number(examplesPerChunk.value || 4),
    maxChunks: Number(maxChunks.value || 20),
    chunkChars: Number(chunkChars.value || 2500),
    validRatio: Number(validRatio.value || 0.15),
    testRatio: Number(testRatio.value || 0.1),
    maxTokens: Number(dataMaxTokens.value || 1800),
    temp: Number(dataTemp.value || 0),
    overwrite: overwriteData.checked,
  };
}

function startElapsedTimer() {
  startedAt = Date.now();
  window.clearInterval(timer);
  timer = window.setInterval(() => {
    const seconds = Math.round((Date.now() - startedAt) / 1000);
    elapsed.textContent = `${seconds}s`;
  }, 500);
}

function startTrainingTimer() {
  trainStartedAt = Date.now();
  window.clearInterval(trainTimer);
  trainTimer = window.setInterval(() => {
    const seconds = Math.round((Date.now() - trainStartedAt) / 1000);
    trainElapsed.textContent = `${seconds}s`;
  }, 500);
}

function startDataTimer() {
  dataStartedAt = Date.now();
  window.clearInterval(dataTimer);
  dataTimer = window.setInterval(() => {
    const seconds = Math.round((Date.now() - dataStartedAt) / 1000);
    dataElapsed.textContent = `${seconds}s`;
  }, 500);
}

async function startRun(event) {
  event.preventDefault();
  resetRun();
  setBusy(true);
  setRunState("running", "Submitting", 5);
  startElapsedTimer();
  addLog(logs, "Queued run");

  try {
    await window.trainer.startRun(runPayload());
  } catch (error) {
    window.clearInterval(timer);
    setBusy(false);
    setRunState("error", "Error", 100);
    output.textContent = error.message;
    addLog(logs, error.message);
  }
}

async function startTraining(event) {
  event.preventDefault();
  try {
    const result = await window.trainer.saveJob({
      id: editingJobId,
      name: jobName.value,
      config: trainingPayload(),
    });
    editingJobId = result.job.id;
    await loadJobs(result.job.id);
    showTab("jobsTab");
  } catch (error) {
    setTrainState("error", "Error", 100);
    adapterStatus.textContent = "Error";
    adapterOutput.textContent = error.message;
    addLog(trainLogs, error.message);
  }
}

async function saveAndRunTraining() {
  try {
    const result = await window.trainer.saveJob({
      id: editingJobId,
      name: jobName.value,
      config: trainingPayload(),
    });
    editingJobId = result.job.id;
    await loadJobs(result.job.id);
    showTab("jobsTab");
    await runSelectedJob();
  } catch (error) {
    setTrainState("error", "Error", 100);
    adapterStatus.textContent = "Error";
    adapterOutput.textContent = error.message;
    addLog(trainLogs, error.message);
  }
}

async function runSelectedJob() {
  if (!selectedJobId) {
    return;
  }
  try {
    resetTraining();
    setTrainingBusy(true);
    setTrainState("running", "Submitting", 5);
    startTrainingTimer();
    addLog(trainLogs, "Queued fine-tuning");
    await window.trainer.runJob(selectedJobId);
    await loadJobs(selectedJobId);
  } catch (error) {
    window.clearInterval(trainTimer);
    setTrainingBusy(false);
    setTrainState("error", "Error", 100);
    addLog(trainLogs, error.message);
    await loadJobs(selectedJobId);
  }
}

async function startDataGeneration(event) {
  event.preventDefault();
  resetDataGeneration();
  setDataBusy(true);
  setDataState("running", "Submitting", 5);
  startDataTimer();
  addLog(dataLogs, "Queued dataset generation");

  try {
    await window.trainer.startDataGeneration(dataPayload());
  } catch (error) {
    window.clearInterval(dataTimer);
    setDataBusy(false);
    setDataState("error", "Error", 100);
    dataPreviewStatus.textContent = "Error";
    dataPreview.textContent = error.message;
    addLog(dataLogs, error.message);
  }
}

window.trainer.onState((data) => {
  if (data.state || data.status || data.progress !== undefined) {
    setRunState(data.state, data.status, data.progress);
  }
  if (Array.isArray(data.logs)) {
    for (const line of data.logs) {
      addLog(logs, line);
    }
  }
  if (data.stats) {
    renderStats(data.stats);
    const generated = Number(data.stats.generation_tokens || 0);
    if (generated > 0 && generated !== lastLoggedStatsToken) {
      lastLoggedStatsToken = generated;
      addLog(logs, summarizeStats(data.stats));
    }
  }
});

window.trainer.onStream((data) => {
  if (data.stream === "stdout") {
    currentStdout += data.text;
    output.textContent = currentStdout.trimStart();
  } else {
    currentStderr += data.text;
    addLog(logs, data.text.trim());
  }
});

window.trainer.onDone((data) => {
  window.clearInterval(timer);
  setBusy(false);
  setRunState(data.state, data.status, data.progress);

  if (data.elapsedMs) {
    elapsed.textContent = `${(data.elapsedMs / 1000).toFixed(1)}s`;
  }
  if (data.stats) {
    renderStats(data.stats);
    addLog(logs, summarizeStats(data.stats));
  }

  if (data.output) {
    output.textContent = data.output;
  }
  if (data.error) {
    output.textContent = data.error;
    addLog(logs, data.error);
  }
  if (data.stderr) {
    for (const line of data.stderr.trim().split(/\r?\n/).filter(Boolean).slice(-12)) {
      addLog(logs, line);
    }
  }

  monitor.classList.remove("json-valid", "json-invalid");
  if (data.parsedJson) {
    jsonStatus.textContent = "Valid";
    monitor.classList.add("json-valid");
    jsonOutput.textContent = JSON.stringify(data.parsedJson, null, 2);
  } else if (data.jsonError) {
    jsonStatus.textContent = "Invalid";
    monitor.classList.add("json-invalid");
    jsonOutput.textContent = data.jsonError;
  } else {
    jsonStatus.textContent = "Waiting";
    jsonOutput.textContent = "";
  }
});

window.trainer.onTrainState((data) => {
  if (data.jobId) {
    selectedJobId = data.jobId;
  }
  if (data.state || data.status || data.progress !== undefined) {
    setTrainState(data.state, data.status, data.progress);
  }
  if (Array.isArray(data.logs)) {
    for (const line of data.logs) {
      addLog(trainLogs, line);
    }
  }
  if (data.stats) {
    renderTrainingStats(data.stats);
    if (Number(data.stats.iteration || 0) > 0) {
      addLog(trainLogs, summarizeTrainingStats(data.stats));
    }
  }
});

window.trainer.onTrainStream((data) => {
  addLog(trainLogs, data.text.trim());
});

window.trainer.onTrainDone((data) => {
  if (data.jobId) {
    selectedJobId = data.jobId;
  }
  window.clearInterval(trainTimer);
  setTrainingBusy(false);
  setTrainState(data.state, data.status, data.progress);
  if (data.stats) {
    renderTrainingStats(data.stats);
    addLog(trainLogs, summarizeTrainingStats(data.stats));
  }
  if (data.stats?.total_seconds) {
    trainElapsed.textContent = `${formatNumber(data.stats.total_seconds, 1)}s`;
  }
  if (data.error) {
    adapterStatus.textContent = "Error";
    adapterOutput.textContent = data.error;
    addLog(trainLogs, data.error);
  } else if (data.state === "complete") {
    adapterStatus.textContent = "Saved";
  } else {
    adapterStatus.textContent = data.status || "Stopped";
  }
  if (data.stderr) {
    for (const line of data.stderr.trim().split(/\r?\n/).filter(Boolean).slice(-12)) {
      addLog(trainLogs, line);
    }
  }
});

window.trainer.onJobsChanged((data) => {
  if (!data.job) {
    return;
  }
  const index = jobs.findIndex((job) => job.id === data.job.id);
  if (index >= 0) {
    jobs[index] = data.job;
  } else {
    jobs.unshift(data.job);
  }
  selectedJobId = data.job.id;
  renderJobsList();
  renderSelectedJob();
});

window.trainer.onDataState((data) => {
  if (data.state || data.status || data.progress !== undefined) {
    setDataState(data.state, data.status, data.progress);
  }
  if (Array.isArray(data.logs)) {
    for (const line of data.logs) {
      addLog(dataLogs, line);
    }
  }
  if (data.stats) {
    renderDataStats(data.stats);
    addLog(dataLogs, summarizeDataStats(data.stats));
  }
});

window.trainer.onDataStream((data) => {
  addLog(dataLogs, data.text.trim());
});

window.trainer.onDataExample((data) => {
  if (!data.example) {
    return;
  }
  dataPreviewRows.push(data.example);
  dataPreviewRows = dataPreviewRows.slice(-5);
  dataPreviewStatus.textContent = `${dataPreviewRows.length} preview rows`;
  dataPreview.textContent = dataPreviewRows
    .map((row) => JSON.stringify(row, null, 2))
    .join("\n\n");
});

window.trainer.onDataDone((data) => {
  window.clearInterval(dataTimer);
  setDataBusy(false);
  setDataState(data.state, data.status, data.progress);
  if (data.stats) {
    renderDataStats(data.stats);
    addLog(dataLogs, summarizeDataStats(data.stats));
  }
  if (data.stats?.total_seconds) {
    dataElapsed.textContent = `${formatNumber(data.stats.total_seconds, 1)}s`;
  }
  if (data.error) {
    dataPreviewStatus.textContent = "Error";
    dataPreview.textContent = data.error;
    addLog(dataLogs, data.error);
  } else if (data.preview) {
    dataPreviewStatus.textContent = "Saved";
    dataPreview.textContent = data.preview;
  }
  if (data.files) {
    dataFilesStatus.textContent = data.state === "complete" ? "Written" : "Stopped";
    dataFiles.textContent = JSON.stringify(data.files, null, 2);
  }
  if (data.stderr) {
    for (const line of data.stderr.trim().split(/\r?\n/).filter(Boolean).slice(-12)) {
      addLog(dataLogs, line);
    }
  }
});

for (const tab of tabs) {
  tab.addEventListener("click", () => showTab(tab.dataset.tab));
}

for (const button of presetButtons) {
  button.addEventListener("click", () => applyTrainingPreset(button.dataset.preset));
}

newJobButton.addEventListener("click", async () => {
  const result = await window.trainer.createJob({
    name: `Coding-only LoRA ${new Date().toLocaleString()}`,
    config: trainingPayload(),
  });
  await loadJobs(result.job.id);
  await openJobEditor(result.job.id);
});

openJobButton.addEventListener("click", () => {
  if (selectedJobId) {
    openJobEditor(selectedJobId);
  }
});

runJobButton.addEventListener("click", runSelectedJob);

stopJobButton.addEventListener("click", async () => {
  if (selectedJobId) {
    await window.trainer.stopJob(selectedJobId);
  }
});

duplicateJobButton.addEventListener("click", async () => {
  if (!selectedJobId) {
    return;
  }
  const result = await window.trainer.duplicateJob(selectedJobId);
  await loadJobs(result.job.id);
});

deleteJobButton.addEventListener("click", async () => {
  if (!selectedJobId) {
    return;
  }
  const job = jobs.find((item) => item.id === selectedJobId);
  if (job && !window.confirm(`Delete "${job.name}"?`)) {
    return;
  }
  await window.trainer.deleteJob(selectedJobId);
  selectedJobId = "";
  await loadJobs();
});

window.addEventListener("scroll", hideHelpTooltip, true);
window.addEventListener("resize", hideHelpTooltip);

for (const button of pickerButtons) {
  button.addEventListener("click", async () => {
    const input = document.querySelector(`#${button.dataset.target}`);
    if (!input) {
      return;
    }
    const result = await window.trainer.selectDirectory({
      currentPath: input.value || input.placeholder,
      title: `Select ${input.closest(".field")?.querySelector("span")?.textContent || "folder"}`,
    });
    if (!result.canceled && result.path) {
      input.value = result.path;
    }
  });
}

form.addEventListener("submit", startRun);
trainForm.addEventListener("submit", startTraining);
dataForm.addEventListener("submit", startDataGeneration);
saveRunJobButton.addEventListener("click", saveAndRunTraining);
stopButton.addEventListener("click", async () => {
  addLog(logs, "Stop requested");
  stopButton.disabled = true;
  await window.trainer.stopRun();
});
stopTrainButton.addEventListener("click", async () => {
  addLog(trainLogs, "Stop requested");
  stopTrainButton.disabled = true;
  await window.trainer.stopJob(editingJobId || selectedJobId);
});
stopDataButton.addEventListener("click", async () => {
  addLog(dataLogs, "Stop requested");
  stopDataButton.disabled = true;
  await window.trainer.stopDataGeneration();
});
clearButton.addEventListener("click", resetRun);
clearTrainButton.addEventListener("click", () => showTab("jobsTab"));
clearDataButton.addEventListener("click", resetDataGeneration);
copyOutputButton.addEventListener("click", async () => {
  await navigator.clipboard.writeText(output.textContent || "");
});

async function loadHealth() {
  try {
    const health = await window.trainer.health();
    const ok =
      health.pythonExists &&
      health.modelExists &&
      health.eventRunnerExists &&
      health.datasetGeneratorExists;
    healthBadge.textContent = ok ? "Ready" : "Check files";
    healthBadge.className = ok ? "health ok" : "health bad";
    runtimePath.textContent = health.defaultModelDir;
    modelDirInput.placeholder = health.defaultModelDir;
    trainModelDir.placeholder = health.defaultModelDir;
    dataModelDir.placeholder = health.defaultModelDir;
    if (!health.pythonExists) {
      addLog(logs, `Missing venv: ${health.pythonBin}`);
    }
    if (!health.modelExists) {
      addLog(logs, `Missing model: ${health.defaultModelDir}`);
    }
    if (!health.eventRunnerExists) {
      addLog(logs, "Missing MLX event runner script");
    }
    if (!health.datasetGeneratorExists) {
      addLog(logs, "Missing dataset generator script");
    }
  } catch (error) {
    healthBadge.textContent = "Error";
    healthBadge.className = "health bad";
    runtimePath.textContent = error.message;
  }
}

applyFieldHelp();
resetRun();
resetTraining();
resetDataGeneration();
showTab("jobsTab");
loadHealth();
loadJobs();
